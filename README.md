# Qwen4-35B-A3B Bare-Metal Metal 4 Engine for Apple Silicon (`qwen4_a3b_mac`)

A custom bare-metal C++20 / Objective-C++ / Metal 4 inference engine for **Qwen4-35B-A3B** (56.8B total parameters: 35B core MoE + 20.5B NVMe-streamed Engram) engineered for Apple Silicon **M5 Pro** (24 GiB unified memory, 307 GB/s LPDDR5X, Apple GPU Family 10 Neural Accelerators).

---

## Benchmarks on Apple M5 Pro (307 GB/s)

### Comparison vs. Reported M5 Pro Engines

| Workload / Setup | Engine & Optimization | RAM | Generation Speed | Prompt Processing (Prefill) |
|---|---|---:|---:|---:|
| **Coding (Speculative, 128K ctx)** | **This engine (`hybrid_q3e` + 4-bit MTP + `Q4_0` KV + NVMe Engram)** | **24 GB** | **145.9 wall / 155.1 GPU tok/s** | **410–530 wall / 615 GPU tok/s** |
| **General / Prose (Speculative, 128K ctx)** | **This engine (`hybrid_q3e` + 4-bit MTP + `Q4_0` KV + NVMe Engram)** | **24 GB** | **123.3 wall / 131.4 GPU tok/s** | **410–530 wall / 615 GPU tok/s** |
| **No Speculation (`M=1`, 128K ctx)** | **This engine (`hybrid_q3e` + `Q4_0` KV + NVMe Engram)** | **24 GB** | **97.0 wall / 99.5 GPU tok/s** | **410–530 wall / 615 GPU tok/s** |
| Standard GGUF (No Drafting, SSD Engram) | `llama.cpp` + UD-IQ4_XS | 24 GB | ~51 tok/s | 400–480 tok/s |
| Standard MLX (Speculative) | oMLX + DFlash2 + 4-bit | 48 GB | 77–89 tok/s | 1,200–1,834 tok/s |
| Coding (Speculative) | Inco Splash + DFlash2 + NVFP4 / UD-Q4_K_M | 48–64 GB | 194–230+ tok/s *(160 @ 130K)* | ~1,900–2,050 tok/s |
| General / Prose (Speculative) | Inco Splash + DFlash2 | 48–64 GB | 98–114 tok/s | ~1,900–2,050 tok/s |

> **24 GiB RAM + NVMe Engram:** Async `pread` Engram prefetching overlaps Layer-2 table reads with GPU execution, adding only **`~2.1–2.9 ms` total stall across 255 generated tokens (`< 0.1%` overhead)** while keeping peak Metal allocation at **`16.89 GB` at 128K context** (`unified_residency=1`, zero macOS wired-memory spikes).

### Detailed Verified M5 Pro (24 GiB) Matrix

Measured on Apple M5 Pro (16-core GPU, 24 GiB unified memory, macOS 26.6.2) with `qwen4_a3b_hybrid_q3e.q4m5` + `qwen4_a3b_4bit_v2.engram` + official 4-bit `qwen4_a3b_4bit_mtp.q4m5` + `--kv-cache q4 --shortlist 32768`:

#### Decode (255 tokens)
| Context | Prompt | Mode | Accept Rate | Avg Toks/Cycle | Wall TPS | GPU TPS | ms/tok | Engram Stall | Metal Alloc |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 65,536 | `general` | `spec=none` (`M=1`) | — | 1.00 | **96.89** | 99.72 | 10.32 | 7.08 ms | 15.93 GB |
| 65,536 | `code_edit` | `spec=mtp` (`k=2`) | 73.79% | 2.48 | **138.59** | 147.52 | 7.22 | 2.65 ms | 16.43 GB |
| 65,536 | `code_edit` | `spec=mtp` (`k=4`) | 64.44% | 3.54 | **141.46** | 151.89 | 7.07 | 1.94 ms | 16.43 GB |
| 131,072 | `general` | `spec=none` (`M=1`) | — | 1.00 | **97.02** | 99.51 | 10.31 | 8.59 ms | 16.35 GB |
| 131,072 | `general` | `spec=mtp` (`k=2`) | 60.17% | 2.20 | **123.30** | 131.35 | 8.11 | 2.89 ms | 16.89 GB |
| 131,072 | `code_edit` | `spec=mtp` (`k=2`) | 79.59% | 2.58 | **145.88** | 155.15 | 6.86 | 2.17 ms | 16.89 GB |

*(Pure 4-bit `qwen4_a3b_4bit_v2.q4m5` with `--kv-cache q4 --max-context 32768 --spec none` runs at `18.74 GB` unified residency, **93.35 tok/s wall / 96.25 tok/s GPU**.)*

#### Prefill (M5 GPU Neural Accelerator `mpp::tensor_ops::matmul2d`)
| Context | Prompt Length | Chunk Size | Wall `prefill_tps` | GPU `prefill_tps` | Metal Alloc |
|---:|---:|---:|---:|---:|---:|
| 65,536 | 1,024 tok | 128 | **477.45 tok/s** | 542.24 tok/s | 16.43 GB |
| 65,536 | 1,024 tok | 256 | **529.89 tok/s** | 614.53 tok/s | 16.43 GB |
| 65,536 | 4,096 tok | 256 | **412.80 tok/s** | 425.67 tok/s | 16.43 GB |
| 131,072 | 4,096 tok | 256 | **410.08 tok/s** | 427.61 tok/s | 16.89 GB |

#### End-to-End Coding Agent (Pi CLI, `--thinking high`, 7.7K system+tools prompt)
- **Cold 7,712-token turn + tool call:** `prefill_tps=345.63 tok/s`, `decode_wall_tps=133.60–135.72 tok/s` (`143.60 tok/s` GPU, `79–81%` MTP acceptance).
- **Follow-up turns (2-slot host-RAM MTP-aware prefix checkpoint):** `7,686/7,710` tokens restored instantaneously — **`0.94s` total end-to-end latency**.

> **In Progress (Wave 1 shaders verified, Wave 2 engine integration next):**
> - **Chunkwise WY Parallel DeltaNet** (`11.2×` faster: `108.1 ms -> 9.63 ms` for 30L @ `T=256`) + **8:1 GQA-Tiled MPP QSA FlashPrefill** (`10.3–44.6×` faster) -> targeting **1,200–1,800+ tok/s prefill**.
> - **DFlash2 parallel 7-token block drafting** (`incoai/Qwen4-35B-A3B-DFlash2`, `~150 MB` Q4 GPU + CPU-only codebooks, `M=8` target verification) -> targeting **190–230+ tok/s coding decode** on 24 GiB M5 Pro.

---

## Architecture Highlights

- **Metal 4.0 + Apple M5 Neural Accelerators:** Runtime-compiled `.metal` shaders via `MTL4Compiler` (`MTLLanguageVersion4_0` + `MetalPerformancePrimitives`), unified single-residency `MTLResidencySet` (zero OS re-wiring spikes), and reusable command-buffer encoding with `MTLSharedEvent` overlap.
- **Full Qwen4-35B-A3B Stack:** 40 layers (30 Gated DeltaNet + 10 Qwen Sparse Attention), 4-stream Hyper-Connections, Top-8 routed over 256 SwiGLU experts + shared expert, untied 248,320-vocab LM head, and Layer-2 PLE + 20.5B NVMe Engram table.
- **`Q4_0` Quantized QSA KV Cache (`6.40 KB/tok`):** 3.30× smaller than FP16 (`144 B`/head, `group_size=32`), keeping FP16 compressed indexer keys lossless so sparse top-k selection stays exact up to 128K context.
- **Hybrid `Q3_G64` Experts + `Q4_G64` Dense:** Saves `3.02 GB` vs. pure 4-bit (`15.43 GB` vs. `18.74 GB` GPU weights) directly from official MLX checkpoints with zero re-quantization loss.

---

## Installation & Setup

### 1. Prerequisites
- **Hardware:** Apple Silicon Mac (M5 Pro / M5 Max recommended for GPU Neural Accelerator `mpp::tensor_ops::matmul2d`; 24 GiB+ unified memory).
- **OS & Toolchain:** macOS 26+ with Xcode Command Line Tools (`MacOSX26.4+` SDK, `clang++` with C++20) and Python 3.10+.
  ```sh
  xcode-select --install
  ```

### 2. Clone & Build
Run all commands from the repository root so the Metal 4 runtime can find `shaders/` and `include/`:

```sh
git clone https://github.com/mhudecheck/qwen4_a3b_mac.git
cd qwen4_a3b_mac

# Build main Metal 4 engine + checkpoint packers
make -j
make build/pack_mlx_qwen4 build/pack_mtp_qwen4 build/pack_dflash2_qwen4

# Run full GPU vs FP32 CPU reference parity suite (80/80 PASS, no checkpoint required)
./build/qwen4_m5 verify

# Optional: synthetic micro & macro benchmarks (no checkpoint required)
./build/qwen4_m5 bench
```

### 3. Download Official Checkpoints
Install `huggingface_hub` (`pip install huggingface_hub`) and download the official MLX 4-bit + 3-bit text checkpoints (for the zero-re-quantization hybrid `15.43 GB` build) plus the official MTP head:

```sh
mkdir -p models

# Official 4-bit MLX checkpoint (dense layers + lossless Q4_G64 NVMe Engram + tokenizer)
hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir models/Qwen4-35B-A3B-4bit-text

# Official 3-bit MLX checkpoint (for hybrid Q3_G64 routed experts -> 128K ctx + MTP on 24 GB)
hf download mlx-community/Qwen4-35B-A3B-3bit --local-dir models/Qwen4-35B-A3B-3bit-text

# Official 4-bit MTP draft head (downloads & packs models/qwen4_a3b_4bit_mtp.q4m5)
python3 tools/download_pack_mtp.py
```

### 4. Pack `.q4m5` Weights & `.engram` NVMe Table

```sh
# 1) Pack pure 4-bit base + 11.5 GB NVMe Engram table (only needs to be packed once)
./build/pack_mlx_qwen4 models/Qwen4-35B-A3B-4bit-text \
  --norm-topk-prob \
  --weights models/qwen4_a3b_4bit_v2.q4m5 \
  --engram models/qwen4_a3b_4bit_v2.engram

# 2) Pack hybrid Q3_G64 routed experts + Q4_G64 dense (15.43 GB GPU, reuses v2.engram)
./build/pack_mlx_qwen4 models/Qwen4-35B-A3B-4bit-text \
  --hybrid-q3-experts models/Qwen4-35B-A3B-3bit-text \
  --norm-topk-prob --skip-engram \
  --weights models/qwen4_a3b_hybrid_q3e.q4m5
```

### 5. Run Standalone CLI

```sh
python3 tools/run_a3b.py \
  --prompt "Write a clean Python interval merger with type annotations." \
  --weights models/qwen4_a3b_hybrid_q3e.q4m5 \
  --engram models/qwen4_a3b_4bit_v2.engram \
  --mtp models/qwen4_a3b_4bit_mtp.q4m5 \
  --spec mtp --draft-k 2 --shortlist 32768 \
  --kv-cache q4 --max-context 131072 --prefill-chunk 256 \
  --steps 256
```

### 6. Run OpenAI-Compatible Server (for Pi CLI / OpenAI Clients)

Start the local server (defaults to `hybrid_q3e.q4m5`, full 4-bit `mtp.q4m5`, `131,072` context, `Q4_0` KV cache, `prefill-chunk 256`, and 2-slot host-RAM prefix checkpointing):

```sh
python3 -u tools/serve_openai.py
# Listening on http://127.0.0.1:8080/v1 (health check: curl http://127.0.0.1:8080/health)
```

To use with **Pi CLI**, add the provider to `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "local-qwen4": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "authHeader": false,
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": false,
        "supportsUsageInStreaming": true,
        "maxTokensField": "max_tokens",
        "supportsReasoningReplay": true
      },
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "name": "Qwen4-35B-A3B (Metal 4 M5)",
          "reasoning": true,
          "input": ["text"],
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
          "contextWindow": 131072,
          "maxTokens": 8192
        }
      ]
    }
  }
}
```

Then run:
```sh
pi --provider local-qwen4 --model qwen4-35b-a3b --thinking high
```

---

## Repository Layout

- `include/qwen4/` — Core engine, Metal 4 runtime, Q4M5 checkpoint format, and Engram streamer headers
- `src/` — Engine (`engine.mm`), Metal 4 runtime (`metal4_runtime.mm`), CLI (`main.cpp`), FP32 CPU reference (`cpu_ref.cpp`), NVMe Engram streamer (`engram_streamer.cpp`)
- `shaders/` — Metal 4.0 compute shaders (`common.metal`, `deltanet_kernels.metal`, `qsa_kernels.metal`, `moe_kernels.metal`, `ple_engram_kernels.metal`, `dflash2_kernels.metal`)
- `tools/` — Checkpoint packers (`pack_mlx_qwen4.cpp`, `pack_mtp_qwen4.cpp`, `pack_dflash2_qwen4.cpp`, `pack_qwen4.py`), CLI runner (`run_a3b.py`), OpenAI server (`serve_openai.py`)
- `docs/` & `reference/` — Architecture references and design review notes
