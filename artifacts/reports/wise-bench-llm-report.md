# Official wise-bench-llm Serving Benchmark Report
**Execution Date:** 2026-06-18 12:17:04
**Platform:** Jetson Thor (sm_110a, unified 122.8 GiB UMA)
**Image Name:** `harbor.edgesync.cloud/weda-ai/weda-llm-base:thor-1.0.0`
**Engine:** vLLM V1

## Benchmark Summary Table
| Profile | Model | MoE Path | Conc | ISL/OSL | Client tok/s | Engine decode tok/s | Mean TTFT (ms) | Mean TPOT (ms) | Prefill | Weight Mem | KV size | Max KV % | Avg Power (W) | Tok/Joule | Max Temp | GPU Clocks | Ranking |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **nemotron3-nano-30b-a3b-nvfp4** | NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 | nvfp4-vllm_cutlass | 16 | 2048/128 | 203.32 | 188.5 tok/s | 2022.8 | 62.7 | 3041.7 tok/s | 18.65 GiB | 5,250,432 | 5.1% | 38.5W | 5.28 | 73.8°C | @[1575,1575,1575] | Rank S (FP4 Quantized MoE) |
| **nemotron3-nano-30b-a3b-nvfp4** | NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 | nvfp4-vllm_cutlass | 32 | 2048/128 | 251.33 | 230.2 tok/s | 2515.0 | 106.9 | 3713.5 tok/s | 18.65 GiB | 5,250,432 | 5.1% | 40.4W | 6.22 | 76.7°C | @[1575,1575,1575] | Rank S (FP4 Quantized MoE) |
| **nemotron3-nano-30b-a3b-nvfp4** | NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 | nvfp4-vllm_cutlass | 64 | 2048/128 | 304.18 | 272.2 tok/s | 3696.9 | 182.5 | 4409.5 tok/s | 18.65 GiB | 5,250,432 | 5.1% | 40.8W | 7.46 | 76.2°C | @[1575,1575,1575] | Rank S (FP4 Quantized MoE) |
| **nemotron3-nano-30b-a3b-nvfp4** | NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 | nvfp4-vllm_cutlass | 8 | 2048/128 | 156.94 | 148.0 tok/s | 1643.9 | 38.2 | 2389.3 tok/s | 18.65 GiB | 5,250,432 | 5.1% | 35.9W | 4.37 | 70.8°C | @[1575,1575,1574] | Rank A (FP4 Quantized MoE) |


*Notes:*
- *Client tok/s = output-token throughput reported by `vllm bench serve` (engine-agnostic, source of truth).*
- *Engine decode tok/s = generation-token rate from the /metrics endpoint over the run window (cross-check).*
- *Avg Power (W) = average power consumption parsed from tegrastats log.*
- *Tok/Joule = Energy Efficiency metric (Client tok/s divided by Avg Power in Watts).*
- *Clocks locked at max frequency and UMA page caches cleared before each benchmark run.*
- *To find the throughput ceiling, run with `--concurrency-sweep '8,16,32,64,128'` and read where Client tok/s plateaus.*