#!/usr/bin/env python3
# ==============================================================================
# WEDA-LLM-BASE — Model Server Launcher
# ==============================================================================
import argparse
import os
import signal
import sys
import urllib.request
from importlib.metadata import PackageNotFoundError, version

# Ensure the root directory is in sys.path so config.loader can be found natively
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.loader import load_llm_config

# Polled by build.sh. In /tmp because the image runs as a non-root user, who
# cannot write the root-owned /wise-edge/weda-llm-base (Bug 61441).
READY_FILE = "/tmp/weda-llm-base.ready"


def autotune_args():
    """Turn FlashInfer's startup autotune off on a vLLM that has the switch. It times every
    GEMM kernel variant before the server is ready: on Thor an FP8 model was still not ready
    after 60 minutes. A profile turns it back on with --enable-flashinfer-autotune in
    extra_serve_args, which comes later on the command line."""
    try:
        major, minor = (int(x) for x in version("vllm").split(".")[:2])
    except (PackageNotFoundError, ValueError) as exc:
        print(f"[serve] vLLM version unknown ({exc}); FlashInfer autotune left at its default")
        return []
    return ["--disable-flashinfer-autotune"] if (major, minor) >= (0, 35) else []


def missing_model_warning(model, cache_dir):
    """Say why the start will fail when the model is not in the cache, or return None.
    HF_HUB_OFFLINE=1 means vLLM never downloads, so a missing model fails the start."""
    if os.path.isdir(os.path.join(cache_dir, "models--" + model.replace("/", "--"), "snapshots")):
        return None
    return (f"[serve] WARN: {model} is not in {cache_dir}; the start will fail. "
            "Download it on the host with scripts/download_models.py --profile <name>.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=str, default=None, help="Config profile to use")
    args = parser.parse_args()

    config_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "llm_config.yaml")
    last_mtime = os.path.getmtime(config_file)

    def launch_vllm():
        try:
            profile = load_llm_config(args.profile, config_path=config_file)
        except Exception as e:
            print(f"[serve.py] Error loading config: {e}")
            return None

        if profile.model_cache_dir:
            os.environ["HUGGINGFACE_HUB_CACHE"] = profile.model_cache_dir
            warning = missing_model_warning(profile.model, profile.model_cache_dir)
            if warning:
                print(warning)
            
        print(f"[serve] Loading profile: {args.profile or 'default'} -> {profile.served_model_name}")
        print(f"[serve.py] Model path: {profile.model}")

        # Build the vLLM command
        cmd = [
            "vllm", "serve", profile.model,
            "--host", os.environ.get("LLM_HOST", "0.0.0.0"),
            "--port", os.environ.get("LLM_PORT", "9000"),
            "--served-model-name", profile.served_model_name,
            "--max-model-len", str(profile.max_model_len),
            "--max-num-seqs", str(profile.max_num_seqs),
            "--gpu-memory-utilization", str(profile.gpu_memory_utilization),
            "--tensor-parallel-size", str(profile.tensor_parallel_size)
        ]

        if profile.trust_remote_code:
            cmd.append("--trust-remote-code")
            
        if profile.revision:
            cmd.extend(["--revision", profile.revision])

        # Add extra serve args from config
        if profile.model_cache_dir:
            cmd.extend(["--download-dir", profile.model_cache_dir])

        cmd.extend(autotune_args())
        if profile.extra_serve_args:
            cmd.extend(profile.extra_serve_args)

        # Set up environment variables for inductor/moe
        env = os.environ.copy()
        env["TORCHINDUCTOR_FREEZING"] = str(profile.inductor_freezing)
        env["LLM_INDUCTOR_FREEZING"] = str(profile.inductor_freezing)
        env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = str(profile.fx_graph_cache)
        # The FP4 kernel is vLLM's choice: 0.35 picks it per model, or takes --moe-backend /
        # --linear-backend in a profile's extra_serve_args.
        
        if profile.env:
            for k, v in profile.env.items():
                env[k] = str(v)

        import subprocess
        try:
            print("[serve.py] Flushing OS page caches and dentries to reclaim UMA memory...")
            subprocess.run(["sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"], check=True)
        except Exception as e:
            print(f"[serve.py] Warning: Could not flush caches: {e}")

        print(f"[serve.py] Executing: {' '.join(cmd)}")
        return subprocess.Popen(cmd, env=env, start_new_session=True)

    def terminate(proc, timeout=30):
        if not (proc and proc.poll() is None):
            return
        try:
            pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            return
        try:
            os.killpg(pgid, signal.SIGTERM)
            proc.wait(timeout=timeout)
        except Exception:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()

    import time

    health_host = os.environ.get("LLM_HOST", "0.0.0.0")
    if health_host in ("", "0.0.0.0", "::"):
        health_host = "127.0.0.1"
    health_url = f"http://{health_host}:{os.environ.get('LLM_PORT', '9000')}/health"
    health_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def clear_ready():
        try:
            os.remove(READY_FILE)
        except FileNotFoundError:
            pass

    def wait_healthy(proc):
        print(f"[serve.py] Waiting for {health_url} to answer 200 before writing {READY_FILE}...")
        while proc.poll() is None:
            try:
                with health_opener.open(health_url, timeout=5) as resp:
                    if resp.status == 200:
                        os.makedirs(os.path.dirname(READY_FILE), exist_ok=True)
                        with open(READY_FILE, "w"):
                            pass
                        print(f"[serve.py] Model server healthy at {health_url}; wrote {READY_FILE}.")
                        return True
            except Exception:
                pass
            time.sleep(2)
        print(f"[serve.py] ERROR: vLLM exited with code {proc.returncode} before {health_url} answered 200.",
              file=sys.stderr)
        return False

    clear_ready()
    process = launch_vllm()
    if process is None:
        print("[serve.py] FATAL: initial launch failed, nothing to serve. Exiting.", file=sys.stderr)
        sys.exit(1)

    try:
        if not wait_healthy(process):
            print("[serve.py] FATAL: the model server never became healthy. Exiting.", file=sys.stderr)
            sys.exit(process.returncode or 1)
    except KeyboardInterrupt:
        terminate(process)
        sys.exit(1)

    try:
        while True:
            time.sleep(2)
            try:
                current_mtime = os.path.getmtime(config_file)
            except OSError:
                continue

            if current_mtime != last_mtime:
                last_mtime = current_mtime
                print("\n[serve.py] Detected change in llm_config.yaml. Restarting vLLM to hot-swap model...\n")
                clear_ready()
                terminate(process)

                # Launch new process
                new_process = launch_vllm()
                if new_process:
                    process = new_process
                    if not wait_healthy(process):
                        print("[serve.py] ERROR: hot-swap model never became healthy -- server is DOWN. "
                              "Waiting for another llm_config.yaml change to retry.", file=sys.stderr)
                else:
                    print("[serve.py] ERROR: hot-swap launch failed -- server is DOWN. "
                          "Waiting for another llm_config.yaml change to retry.", file=sys.stderr)
    except KeyboardInterrupt:
        terminate(process)

if __name__ == "__main__":
    main()
