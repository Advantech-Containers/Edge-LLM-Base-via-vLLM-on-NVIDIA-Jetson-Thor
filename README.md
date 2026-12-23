# WISE-Edge WEDA-LLM-BASE — Edge LLM Serving on NVIDIA Jetson Thor

A hardware-accelerated OpenAI-compatible LLM serving pipeline designed for the **NVIDIA Jetson AGX Thor (sm_110a)** platform. The application runs native NVFP4, MXFP4, and BF16 models via vLLM with Thor-specific architecture optimizations already wired in.

This repository provides full orchestration for serving edge intelligence — from automatic environment hydration to automated reproducible hardware benchmarking.

## Features

| Capability | What it does |
|---|---|
| FP4 on Blackwell | NVFP4 checkpoints run with CUDA graphs enabled; vLLM picks the FP4 kernel per model (see *FP4 kernels* below). |
| OpenAI-compatible API | Exposes standard endpoints (`/v1/chat/completions`, `/v1/models`) on port 9000; with host networking on, the engine process also opens several other TCP listeners on the host for its own internal use, not for client traffic. |
| Thor `sm_110a` compilation | Automatically repoints Triton's bundled `ptxas` to CUDA 13.0, fixing cold kernel compile crashes. |
| Persistent compile cache | Keeps the `torch.compile` output in a host folder (`VLLM_CACHE_DIR`, default `./model_cache/vllm`), so a restart reuses it instead of compiling again. |
| Health-gated startup | `./build.sh --run` waits up to 1200s for `/health` to report ready before returning, and exits non-zero if the server never becomes healthy. |
| One-command operation | `./build.sh` (or `--run` to skip the pull) builds, launches, and drops you into an interactive shell; `--shell` re-attaches a shell to a container that's already running. An unrecognised flag is refused rather than falling through to the default flow, and `--run`/`./build.sh` against an already-running stack is refused rather than recreating it silently. |
| Configuration-driven execution | `config/llm_config.yaml` is the single source of truth for all serve arguments, profiles, and routing. |

---

## 🧭 System Overview

```mermaid
flowchart LR
    classDef mgmt    fill:#dae8fc,stroke:#6c8ebf,color:black
    classDef domain  fill:#e1d5e7,stroke:#9673a6,color:black
    classDef service fill:#d5e8d4,stroke:#82b366,color:black
    classDef infra   fill:#ffffff,stroke:dimgray,color:black

    Ext_Hub[("Hugging Face Hub")]:::infra
    Ext_Reg[("Registry: weda-llm-base:1.1.0-thor")]:::infra
    Client["OpenAI-compatible client"]:::mgmt

    subgraph Host["Jetson AGX Thor host, JetPack 7.1"]
        Op_Build["build.sh: preflight, pull, start, health wait"]:::mgmt
        Op_Dl["scripts/download_models.py"]:::mgmt
        Cfg_Env[".env: image, cache paths, port"]:::domain
        Cfg_Llm["config/llm_config.yaml: profiles and serve args"]:::domain
        Vol_Hf[("HF_CACHE: model weights")]:::infra
        Vol_Vllm[("VLLM_CACHE_DIR: torch.compile cache")]:::infra
        Vol_Moe[("artifacts/moe-configs: tuned MoE configs, tiktoken")]:::infra
        Vol_Logs[("test_logs: wise-bench scorecards")]:::infra

        subgraph Ctr["Container weda-edge-llm, nvidia runtime, host network"]
            Svc_Entry["entrypoint.sh: Triton ptxas to CUDA 13"]:::service
            Svc_Serve["scripts/serve.py: active profile to vllm serve args"]:::service
            Svc_Vllm["vLLM 0.35 OpenAI server, port 9000"]:::service
            Svc_Bench["wise-bench"]:::service
        end

        Hw_Gpu["Thor GPU sm_110a: NVFP4, MXFP4, BF16"]:::infra
    end

    Ext_Hub -->|download, online once| Op_Dl
    Cfg_Llm --> Op_Dl
    Op_Dl --> Vol_Hf
    Ext_Reg -->|docker pull| Op_Build
    Cfg_Env --> Op_Build
    Op_Build -->|docker compose up| Svc_Entry
    Op_Build -.->|polls /health| Svc_Vllm
    Svc_Entry --> Svc_Serve
    Cfg_Llm -->|mounted read-only| Svc_Serve
    Svc_Serve --> Svc_Vllm
    Vol_Hf -->|offline, HF_HUB_OFFLINE=1| Svc_Vllm
    Vol_Moe --> Svc_Vllm
    Svc_Vllm <-->|compiled graph| Vol_Vllm
    Svc_Vllm --> Hw_Gpu
    Client -->|/v1/chat/completions, /v1/models| Svc_Vllm
    Svc_Bench -->|benchmark requests| Svc_Vllm
    Svc_Bench --> Vol_Logs
```

Models are downloaded on the host once (step 1 below); the container itself never goes online. `build.sh`
starts the container and waits for `/health`, and clients then talk to the vLLM server on port 9000.

---

## 🏎️ Performance (Top 3 Benchmark Profiles)

| Rank | Profile | Model | Arch | Quant | Conc | ISL/OSL | tok/s | TPOT (ms) |
|:----:|---------|-------|------|-------|:----:|:-------:|------:|----------:|
| 🥇 | `qwen3.6-35b-a3b-nvfp4` | Qwen3.6-35B-A3B | MoE 35B | NVFP4 | 8 | 1024/256 | **202.20** | 31.9 |
| 🥈 | `nemotron3.5-lightning-30b-a3b-nvfp4` | Nemotron-3.5-Lightning-30B-A3B | MoE 30B | NVFP4 | 8 | 1024/256 | **182.63** | 35.1 |
| 🥉 | `gemma4-26b-a4b-nvfp4` | Gemma-4-26B-A4B | MoE 26B | NVFP4 | 8 | 1024/256 | **165.91** | 41.1 |

*Jetson AGX Thor, vLLM 0.35.0, 2026-12-16, 90 W mode, clocks not locked, 8192-token window, mean of three runs
(Task 62277). The reports in `artifacts/reports/` are older: vLLM 0.20.0, mostly models no longer shipped.*

---

## ⚙️ Target System & Host Prerequisites

The application is optimized for **NVIDIA Jetson AGX Thor** running **JetPack 7.1** or newer.

### Hardware & Driver Requirements

| Component | Why it is needed | Configuration |
|---|---|---|
| **[NVIDIA JetPack](https://developer.nvidia.com/embedded/jetpack) ≥ 7.1** | Provides CUDA 13 and TensorRT. | Must be installed on the Jetson Thor host. |
| **Docker + NVIDIA Runtime** | Required to launch the hardware-accelerated serving container. | Verify via `docker info \| grep -i nvidia`. |
| **Model Cache Directory** | Target models must be downloaded and present on the host to support air-gapped deployments. | Mounted to container via `.env` (`HF_CACHE`). |
| **Jetson MAXN Power Profile** | Maximizes clock rates for GPU/CPU UMA architectures during benchmarking. | `sudo nvpmodel -m 0 && sudo jetson_clocks` |

---

## 🤖 Embedded AI Models

The edge intelligence pipeline is pre-configured to run the following models locally:

| Model | Role | Specs & Precision | Profile |
|---|---|---|---|
| **Qwen3.6-35B-A3B** | High-throughput reasoning MoE | NVFP4 (Thor native), vLLM ≥ 0.35 | `qwen3.6-35b-a3b-nvfp4` |
| **Nemotron-3.5-Lightning-30B-A3B** | High-throughput reasoning MoE, hybrid Mamba | NVFP4 (Thor native), vLLM ≥ 0.35 | `nemotron3.5-lightning-30b-a3b-nvfp4` |
| **Qwen3.8-27B** | Dense model for text and images; slower, 75 tok/s with 8 requests at a time and 13 with one | NVFP4 (Thor native) | `qwen3.8-27b-nvfp4` |
| **Gemma-4-26B-A4B** | Advanced visual-semantic embedding and QA | NVFP4 (Thor native) | `gemma4-26b-a4b-nvfp4` |
| **gpt-oss-120b** | Largest model, offline/batch reasoning | MXFP4 | `gpt-oss-120b-mxfp4` |
| **Qwen3-0.6B** | Default; a quick check that serving works | BF16 | `qwen3-0.6b-sanity` |

The two models marked vLLM ≥ 0.35 do not load on a vLLM 0.20 image; the container log prints the
image's version at start.

All six started and answered on Thor with the `1.1.0-thor` image on 2026-12-19. Qwen3.6, Qwen3.8 and Gemma 4
also answered a question about an image, Gemma 4 and gpt-oss one about a 20,000-token prompt.

---

## 🏎️ End-to-End Jetson Optimizations

To achieve real-time (150+ tok/s) execution on the Jetson Thor system, WEDA-LLM-BASE implements a specialized edge optimization stack:

1. **FP4 kernels (vLLM 0.35)**
   * vLLM picks the kernel for each model; the bundle sets none. On Thor the dense Qwen3.8-27B runs on the FlashInfer CUTLASS FP4 kernel (`FlashInferCutlassNvFp4LinearKernel`), which computes in FP4.
   * For the MoE profiles Qwen3.6-35B-A3B, Nemotron-3.5-Lightning-30B-A3B and Gemma-4-26B-A4B it picks Marlin weight-only FP4 (`MarlinExperts [w=nvfp4, a=none]`): the weights stay FP4 in memory, the arithmetic runs in 16 bit. vLLM 0.35 has no FP4 MoE kernel that computes in FP4 on Thor: asked for its CUTLASS one (`--moe-backend=cutlass`), it stops with "does not support the deployment configuration since kernel does not support current device". The log then says "Your GPU does not have native support for FP4 computation…"; that is expected. It is not the W4A16 Marlin kernel of the *garbage output* entry in `TROUBLESHOOTING.md`, and these models answer correctly. The speeds in the Performance table were measured on vLLM 0.35.0.
2. **Triton Compiler Bridge**
   * Automatically repoints Triton's bundled legacy `ptxas` toolchain to the system's native CUDA 13.0 `/usr/local/cuda/bin/ptxas`. This prevents silent kernel compilation failures when targeting the novel `sm_110a` streaming multiprocessors.
3. **Unified Config Routing**
   * Replaced ad-hoc shell parameters with `config/llm_config.yaml`. Profiles automatically configure the engine based on quantization format (e.g. dropping inductor configs for AWQ/FP8, enabling them for FP4).
4. **Persistent Compilation Caching**
   * `VLLM_CACHE_ROOT` points vLLM at `/models/vllm-cache`, a host folder (`VLLM_CACHE_DIR` in `.env`, default `./model_cache/vllm`) that `./build.sh` creates as your user. The `torch.compile` step runs on the first start of a profile; later starts load the compiled graph from the folder. Delete the folder to force a new compilation.
5. **Air-Gapped Default**
   * Enforces `HF_HUB_OFFLINE=1` natively to prevent silent network blocking or degraded startup times in isolated industrial environments. The engine's own usage-statistics report, which otherwise opens an outbound connection on a fresh start, is disabled the same way: `docker-compose.yml` also sets `VLLM_NO_USAGE_STATS=1` and `DO_NOT_TRACK=1` for the container, so no extra operator step is needed for a fully air-gapped host.

---

## 📁 Repository Layout

```
.
├── README.md                ← you are here
├── TROUBLESHOOTING.md       ← operator reference (errors, fixes, debug workflow)
├── docker-compose.yml       ← service orchestration (volume mounts, healthchecks)
├── build.sh                 ← canonical entry point: preflight, container dispatch
├── entrypoint.sh            ← container init, ptxas patch, deps check
├── download_tiktoken.py     ← pre-fetch tiktoken encodings (air-gapped hosts)
├── .env                     ← fill host paths (HF_TOKEN only for gated models)
│
├── config/
│   ├── __init__.py          ← makes config/ importable by scripts/serve.py
│   ├── llm_config.yaml      ← 🧠 single source of truth for profiles & serve args
│   └── loader.py            ← python parser for dynamic config injection
│
├── scripts/
│   ├── download_models.py   ← download models to cache directory
│   ├── serve.py             ← vLLM server launch script (runs in container)
│   └── wise-bench           ← runs the verification scorecard that is in the image
│
├── artifacts/
│   ├── moe-configs/         ← tuned MoE layer JSONs for Thor
│   └── reports/             ← wise-bench output reports
│
└── test_logs/               ← output directory for test suite scorecards
```

---

## 🚦 Local Startup & Verification

### Before You Start: Configure .env
Before launching the pipeline, you must configure your environment variables. Update the `.env` file to specify where models should be cached on the host.

Set `HF_CACHE` to your own host's model cache directory:
```bash
# Point this to your host's actual model cache folder
HF_CACHE="/home/<user-name>/.cache/huggingface"
```

### 1. Download Models to the Cache (on host terminal)
The container runs with `HF_HUB_OFFLINE=1`, so **models must already be present in
`HF_CACHE` before launch** — nothing is fetched at serve time. A model that is
missing is a start-up failure, not a slow first run.

`scripts/download_models.py` resolves everything through `config/llm_config.yaml`
— no repo id is ever typed by hand, so adding a profile makes its model
downloadable automatically.

```bash
python3 scripts/download_models.py                     # default_profile's model only
python3 scripts/download_models.py --list              # profiles and their models
python3 scripts/download_models.py --profile <NAME>    # one specific profile
python3 scripts/download_models.py --all               # every model (large: incl. 120B)
```

With no flag it fetches **only** the default profile's model — enough to boot,
since a bare `./build.sh --run` serves `default_profile`. Downloading everything
requires `--all`.

None of the shipped models is gated, so `HF_TOKEN` in `.env` is only needed if you
add a profile for a gated repository.

### 2. Build & Launch Container (on host terminal)
Run the build script to start the container in serving mode:
```bash
./build.sh --run
```
`./build.sh --run` does not return until the `/health` endpoint reports `200 OK`, and exits non-zero if it never does within 1200s. (The first launch will take ~2 minutes to compile CUDA graphs).

### 3. Query the Model (OpenAI-compatible)
In another host terminal, send a completion request:
```bash
curl http://localhost:9000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-0.6b-sanity",
    "messages": [{"role": "user", "content": "Explain edge AI in one sentence."}],
    "max_tokens": 1024
  }'
```
The answer is in `message.content`. Except for Gemma 4, the models think first; their thinking is in
`message.reasoning` and counts towards `max_tokens`. If `content` is empty and `finish_reason` is `length`,
raise `max_tokens`.

### Serve another model
The server runs one model at a time: the `default_profile` of `config/llm_config.yaml`, shipped as the
small test model `qwen3-0.6b-sanity`. Naming another model in a request does not load it; the server
answers 404. To serve, for example, Gemma 4:

1. Download it: `python3 scripts/download_models.py --profile gemma4-26b-a4b-nvfp4`
2. Stop the server: `./build.sh --stop`
3. Set `default_profile: gemma4-26b-a4b-nvfp4` in `config/llm_config.yaml`
4. Start it: `./build.sh --run`, and wait until it reports the server healthy (Gemma 4 took about 4.5 minutes on Thor)
5. Send the request with the profile's `served_model_name`:
```bash
curl http://localhost:9000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma4-26b-a4b-nvfp4",
    "messages": [{"role": "user", "content": "Explain edge AI in one sentence."}],
    "max_tokens": 1024
  }'
```

To ask about an image, serve Qwen3.6, Qwen3.8 or Gemma 4 as above and send the picture in base64 inside the message. The
request is too long for the command line, so write it to a file first:
```bash
python3 - photo.png <<'PY' > request.json
import base64, json, sys
image = base64.b64encode(open(sys.argv[1], "rb").read()).decode()
print(json.dumps({
    "model": "qwen3.8-27b-nvfp4",
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
        {"type": "text", "text": "What is in this image?"}]}],
    "max_tokens": 4096}))
PY
curl http://localhost:9000/v1/chat/completions \
  -H "Content-Type: application/json" \
  --data-binary @request.json
```
For a JPEG, write `data:image/jpeg;base64,`. The profile that is running must be one of the three above.

### 4. Interactive Debugging & System Checks
`--shell` attaches to a container that is already running, so with the stack up from step 2 above, drop straight into it:
```bash
./build.sh --shell

# Inside container: run the functional verification scorecard
./scripts/wise-bench
```
If the stack is stopped, start it first (`./build.sh` or `./build.sh --run`), then run `--shell`.

---

## 🛠️ Troubleshooting

Hit an error at any step above — build, launch, download, query or benchmark —
see **[TROUBLESHOOTING.md](TROUBLESHOOTING.md)** for known failures, their causes
and fixes, plus the debug workflow.
