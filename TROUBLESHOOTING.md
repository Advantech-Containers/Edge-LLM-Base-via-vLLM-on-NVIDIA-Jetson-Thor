# Troubleshooting Guide: WEDA LLM Container Project

This guide covers common errors encountered when configuring, building, and orchestrating LLM serving containers with `vLLM` on the Jetson Thor (`sm_110a`) platform.

---

## 1. Container & Orchestration Issues

### "No Module Named 'config'" or "No Module Named 'polars'"
**Symptom:** When running `serve` or test modes inside the container, python throws `ModuleNotFoundError`.
**Cause:** 
- **config**: The `config` module is loaded dynamically by `scripts/serve.py`. If the `docker-compose.yml` does not have a volume mount connecting the host's `./config` directory, it fails to import.
- **polars**: The package isn't present in the base image.
**Fix:** 
1. Ensure your `docker-compose.yml` explicitly mounts the `./config` directory (`- ./config:/wise-edge/weda-llm-base/config:ro`).
2. Make sure to completely stop and recreate the container (e.g. `./build.sh --stop` then `./build.sh --run`), as bind-mount changes are not picked up by a simple container restart.

### `huggingface_hub.errors.LocalEntryNotFoundError: Cannot find an appropriate cached snapshot folder...`
**Symptom:** The model server crashes at startup with `huggingface_hub.errors.LocalEntryNotFoundError: Cannot find an appropriate cached snapshot folder for the specified revision on the local disk and outgoing traffic has been disabled. To enable repo look-ups and downloads online, pass 'local_files_only=False' as input.`
**Cause:** With `HF_HUB_OFFLINE=1` the server never fetches over the network, so this is always a cache-content problem: either `HF_CACHE` points at the wrong host directory (when a script runs inside the container as root, `~` expands to `/root`, so a host cache at `/home/user/.cache/huggingface` is invisible unless explicitly mounted), or `HF_CACHE` is correct but the profile's model was never downloaded into it.
**Fix:** 
1. Define the correct host path in your `.env` file (e.g., `HF_CACHE="/home/<user-name>/.cache/huggingface"`), and restart the container so `docker-compose` binds `${HF_CACHE}` to `/models/huggingface`.
2. If the path is already correct, download the profile's model into it: `python3 scripts/download_models.py` (or `--profile <NAME>`), then restart.

---

## 2. Model Loading & Correctness

### W4A16 / compressed-tensors Marlin MoE emits garbage on Thor
**Symptom:** Server is healthy and fast, but output is gibberish — repeated `!` under greedy decode (single-token collapse) or multilingual garbage tokens.
**Cause:** The Marlin W4A16 / compressed-tensors MoE dequant kernel is numerically broken on Blackwell sm_110a, in both eager and compiled mode (upstream: vLLM #37030, #41511).
**Fix:** Do not serve W4A16/compressed-tensors MoE models on Thor. Serve NVFP4 (native FP4, correct), FP8, or BF16. *NVIDIA's published 226 tok/s W4A16 figure is on this broken path; throughput off this path is not a valid baseline.*

### `Quantization method specified in the model config... does not match`
**Symptom:** Startup crashes due to a mismatch between `awq_marlin` and `compressed-tensors`.
**Cause:** Forcing `--quantization=awq_marlin` on a model whose config declares `compressed-tensors`.
**Fix:** Remove the `--quantization` flag entirely and let vLLM auto-detect.

### `KeyError: '...experts.w2_weight_scale'` or `'...experts.w2_input_scale'`
**Symptom:** Nemotron-3.5-Lightning or Qwen3.6-35B-A3B stops while loading weights, e.g. `KeyError: 'layers.1.mixer.experts.w2_weight_scale'`.
**Cause:** The image has vLLM 0.20, which cannot read these NVFP4 checkpoints.
**Fix:** Use an image with vLLM 0.35 or later (`LLM_IMAGE` in `.env`). The container log prints the version at start.

### Server not ready for an hour or more on vLLM 0.35
**Symptom:** The weights load without an error, then `/health` does not answer and `./build.sh` reports its 1200 s timeout.
**Cause:** FlashInfer's autotune times every GEMM kernel variant before the server is ready. `scripts/serve.py` turns it off with `--disable-flashinfer-autotune`.
**Fix:** Remove `--enable-flashinfer-autotune` from the profile's `extra_serve_args`, or add `--disable-flashinfer-autotune` when you start `vllm serve` by hand.

---

## 3. NVFP4 Compile & Kernel Errors

### `ptxas-blackwell fatal : Value 'sm_110a' is not defined`
**Symptom:** During the first startup, `torch.compile` crashes with an `sm_110a` compilation error.
**Cause:** Triton's bundled `ptxas` binaries predate Blackwell architectures (`sm_110a`), causing the compilation of FP8 or NVFP4 CUTLASS kernels to fail.
**Fix:** The container's `entrypoint.sh` automatically repoints Triton's bundled `ptxas` to the system's CUDA 13.0 toolkit binary. Ensure you do not bypass the entrypoint script (e.g. do not use `docker run ... bash`).

### `RuntimeError: Unsupported node from codegen: ...embed_tokens_weight` or `Cannot cache a graph with freezing enabled`
**Symptom:** vLLM 0.20 codegen regression interacting with inductor freezing for NVFP4 MoE.
**Cause:** Inductor freezing is enabled via ModelOpt, breaking vLLM 0.20's piecewise codegen.
**Fix:** Keep `--compilation-config={"inductor_compile_config":{"freezing":false}}` in the serve command/profile.

### Build/JIT failures mentioning `curand_kernel.h` or `nvrtc.h`
**Symptom:** The FlashInfer FP4 JIT path fails on missing dev headers.
**Cause:** Aggressive image stripping removed dev headers; FlashInfer FP4 cubins for sm_110a are missing.
**Fix:** Route around the JIT by naming another kernel in the profile's `extra_serve_args`: `--moe-backend=marlin` for the MoE layers, `--linear-backend` for the others. vLLM 0.35 picks the FP4 kernel per model by itself; the shipped profiles name none.

---

## 4. Memory & Performance

### OOM at startup, or `Free memory < budget`
**Symptom:** Container crashes during KV cache allocation.
**Cause:** `gpu_memory_utilization` is too high, or the host has churned/held UMA from prior runs.
**Fix:** Clear the host memory caches before a timed run:
```bash
./build.sh --stop
sudo sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'
```

### KV cache much smaller than expected (e.g. ~33 GiB instead of ~50 GiB)
**Symptom:** Reduced max concurrency due to low KV cache capacity.
**Cause:** Residual host/UMA memory from earlier containers.
**Fix:** Run the `drop_caches` commands above.

### Throughput below the expected tok/s
**Causes & Fixes:**
1. **Clocks not locked:** Lock host clocks before benchmarking: `sudo nvpmodel -m 0 && sudo jetson_clocks`.
2. **Concurrency too low:** Sweep concurrency with vLLM's own bench client — see `vllm bench sweep serve --help` inside the container (e.g. `docker compose run --rm weda-llm-base bench sweep serve --help`) for available flags. At low concurrency, GPU utilization is poor.
3. **Churned memory:** Clear host memory before benchmarking.

---

## 5. Build & Platform Notes (Maintainers)

- **Wrong torch wheel silently installed:** pip prioritizes the PyPI `manylinux` CPU wheel over the jetson-ai-lab wheel. Use `--index-url https://pypi.jetson-ai-lab.io/sbsa/cu130` explicitly.
- **transformers 5.x API incompatibility:** vLLM 0.20 crashes against transformers 5.x. Pin `transformers==5.6.0`.
- **FlashInfer lock conflicts:** FlashInfer is pinned tightly against specific torch/CUDA. It must be lock-excluded in `source_builds`.

---

## 6. Operator Mistakes at Launch

### Missing executable bit on `build.sh`
**Symptom:** `bash: line 1: ./build.sh: Permission denied`
**Cause:** The script lost its executable bit, typically from a copy or clone that does not preserve file modes.
**Fix:** `chmod +x build.sh`, then re-run.

### CRLF line endings in `build.sh`
**Symptom:** `/usr/bin/env: 'bash\r': No such file or directory` followed by `/usr/bin/env: use -[v]S to pass options in shebang lines`.
**Cause:** The script was saved or transferred with Windows-style (CRLF) line endings, which breaks the `#!/usr/bin/env bash` shebang.
**Fix:** Convert the file to Unix line endings (e.g. `dos2unix build.sh` or `sed -i 's/\r$//' build.sh`), then re-run.

### Missing `.env`
**Symptom:** `[FAIL]  .env not found at <bundle-root>/.env`
**Cause:** `.env` was deleted, renamed, or never created from the shipped template.
**Fix:** Recreate `.env` in the bundle root with the three variables `build.sh` refuses to start without, and `HF_CACHE`, then re-run:
```bash
LLM_IMAGE=harbor.edgesync.cloud/weda-release/weda-llm-base:1.1.0-thor
LLM_CONTAINER_NAME=weda-edge-llm
LLM_PORT=9000
HF_CACHE="/home/<user-name>/.cache/huggingface"
```
Set `HF_TOKEN` as well only for gated models (see "Before You Start: Configure .env" in README.md).

### Wrong image tag in `LLM_IMAGE`
**Symptom:** `Error manifest for <registry>/<image>:<tag> not found: manifest unknown: manifest tagged by "<tag>" is not found`, followed by `Error response from daemon: manifest for <registry>/<image>:<tag> not found: ...`.
**Cause:** `LLM_IMAGE` in `.env` names a tag the registry does not publish.
**Fix:** Set `LLM_IMAGE` in `.env` back to the shipped tag, then re-run:
```bash
LLM_IMAGE=harbor.edgesync.cloud/weda-release/weda-llm-base:1.1.0-thor
```

### Docker daemon not accessible (user not in the engine's group)
**Symptom:** `[FAIL]  Docker daemon not running or not accessible.`
**Cause:** The invoking user is not a member of the `docker` group (or an equivalent group granting engine-socket access), so the daemon socket is unreadable even though the daemon itself is running.
**Fix:** Add the user to the `docker` group (`sudo usermod -aG docker $USER`), start a new login shell so group membership takes effect, then re-run.

### Misspelt or missing profile key in `config/llm_config.yaml`
**Symptom:** The container log shows `[serve.py] Error loading config: No profile_name provided and no default_profile set in config.` followed by `[serve.py] FATAL: initial launch failed, nothing to serve. Exiting.`; the container then exits and the launcher reports `[FAIL]  Container 'weda-edge-llm' exited before the model server became healthy. Check: docker logs weda-edge-llm` rather than waiting out the full timeout.
**Cause:** `default_profile:` in `config/llm_config.yaml`, or the profile name it points to, is misspelt or missing, so `config/loader.py` has no profile to resolve.
**Fix:** Correct the key in `config/llm_config.yaml` to match an existing profile block, then re-run.

### Interrupting the launcher during hydration
**Symptom:** An interrupt (e.g. `Ctrl-C`) while the launcher is printing `Waiting for environment hydration: up to 1200s for the model server to answer /health with 200 on port 9000`.
**Cause:** The container is already started and keeps hydrating in the background; the interrupt only stops the host-side launcher script that is polling the marker `/tmp/weda-llm-base.ready` inside the container and `/health` for readiness.
**Fix:** Nothing to undo. Check readiness directly — `curl -s http://localhost:9000/health` or `docker logs -f weda-edge-llm` — or attach with `./build.sh --shell` once the container is running; the API becomes available once hydration finishes on its own.

### Starting the stack a second time while it is already running
**Symptom:** Running `./build.sh` or `./build.sh --run` while `weda-edge-llm` is already up is refused: `[FAIL]  Container 'weda-edge-llm' is already running and healthy and was left untouched. Stop it first with: ./build.sh --stop`.
**Cause:** A previous `./build.sh --run` (or `./build.sh`) already started the stack.
**Fix:** Use `./build.sh --shell` to attach to the running container, or `./build.sh --stop` first if you need to recreate it (for example after a bind-mount or `.env` change). A start repeated while the container is still loading its model is not refused: the launcher waits for that container instead of recreating it.

### An unrecognised launcher flag
**Symptom:** A mistyped or unknown flag is refused: `[FAIL]  Unknown option: <flag>`, followed by the usage text, exit code 2.
**Cause:** `build.sh`'s flag parser rejects any token it does not recognise instead of falling through to the default build-and-launch flow.
**Fix:** Run `./build.sh --help` to see the valid flags, correct the typo, then re-run.
