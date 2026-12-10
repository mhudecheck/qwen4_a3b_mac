# Qwen4-35B-A3B Bare-Metal Metal 4 Engine for Apple Silicon (`qwen4_a3b_mac`)

A custom bare-metal C++20 / Objective-C++ / Metal 4 inference engine for **Qwen4-35B-A3B** (56.8B total parameters: 35B core MoE + 20.5B NVMe-streamed Engram) engineered for Apple Silicon **M5 Pro** (24 GiB unified memory, 307 GB/s LPDDR5X, Apple GPU Family 10 Neural Accelerators).

---

**Verification modes:** By default, draft acceptance uses the same one-token target as greedy decode. For throughput instead, pass `--parallel-verify` to the native CLI or Python wrappers. It verifies several candidates per target pass and can return different tokens from greedy. The historical speculative throughput figures below used batched verification; they are not default-mode speeds. See [current measurements](docs/BENCHMARKS.md).

## Benchmarks on Apple M5 Pro (307 GB/s)

### Reported engine results (128K configured capacity, not measured prompt length)

| Workload / Setup | Engine & Optimization | RAM | Generation Speed | Prompt Processing (Prefill) |
|---|---|---:|---:|---:|
| **Structured Reasoning / Math (128K capacity)** | **This engine (`hybrid_q3e` + DFlash2 Q4 `K=5..7` + `Q4_0` KV + NVMe Engram)** | **24 GB** | **189.6 wall / 196.0 GPU tok/s** *(7.08 tok/c)* | **829–921 wall / 1,002–1,127 GPU tok/s** |
| **Coding (Speculative, 128K capacity)** | **This engine (`hybrid_q3e` + DFlash2 Q4 / 4-bit MTP + `Q4_0` KV)** | **24 GB** | **145.9–158.7 wall / 155.2–166.4 GPU tok/s** | **829–921 wall / 1,002–1,127 GPU tok/s** |
| **General / Prose (Speculative, 128K capacity)** | **This engine (`hybrid_q3e` + 4-bit MTP `K=2` / DFlash2 `K=3` + `Q4_0` KV)** | **24 GB** | **123.3 wall / 131.4 GPU tok/s** *(MTP)* / **98.5 wall** *(DFlash2)* | **829–921 wall / 1,002–1,127 GPU tok/s** |
| **No Speculation (`M=1`, 128K capacity)** | **This engine (`hybrid_q3e` + `Q4_0` KV + NVMe Engram)** | **24 GB** | **97.0 wall / 99.5 GPU tok/s** | **829–921 wall / 1,002–1,127 GPU tok/s** |

> **24 GiB RAM + NVMe Engram:** Async `pread` Engram prefetching overlaps Layer-2 table reads with GPU execution, adding only **`~0.47–2.2 ms` total stall across 255 generated tokens (`< 0.1%` overhead)** while keeping peak Metal allocation at **`16.52 GB` (`DFlash2 Q4`) / `16.89 GB` (`4-bit MTP`) at 128K context** (`unified_residency=1`, zero macOS wired-memory spikes).

For exact workload definitions, repeatable commands, and the limits of the historical numbers, see [Benchmark methodology](docs/BENCHMARKS.md). For validation and the baseline parity correction, see [release checks](docs/RELEASE_CHECKS.md).

---

### Detailed Verified M5 Pro (24 GiB) Matrix

Measured on Apple M5 Pro (16-core GPU, 24 GiB unified memory, macOS 26.6.2) with `qwen4_a3b_hybrid_q3e.q4m5` + `qwen4_a3b_4bit_v2.engram` + `--kv-cache q4 --max-context 131072 --prefill-chunk 512` (`unified_residency=1` throughout, **83/83 `verify` PASS**):

#### 1. Prefill (Chunkwise WY Parallel DeltaNet + 8:1 GQA/MPP32 QSA + M5 MPP Dense/MoE)
| Prompt Tokens | Chunk | Draft Model | Wall ms | Wall `prefill_tps` | GPU ms | GPU `prefill_tps` | Metal Alloc |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1,024 | 512 | `none` | 1578.1 | 648.9 tok/s | 909.0 | **1,126.55 tok/s** | 16.35 GB |
| 1,024 | 512 | `dflash2_q4` | 1235.7 | **828.72 tok/s** | 915.7 | **1,118.28 tok/s** | 16.52 GB |
| 4,096 | 512 | `none` | 4445.1 | **921.47 tok/s** | 4086.7 | **1,002.27 tok/s** | 16.35 GB |
| 7,712 | 512 | `none` | 8771.5 | **879.21 tok/s** | 8414.9 | **916.47 tok/s** | 16.35 GB |
| 7,712 | 512 | `dflash2_q4` | 8912.3 | **865.33 tok/s** | 8404.5 | **917.60 tok/s** | 16.52 GB |

*(Standalone kernel speedups vs. naive prefill: 30L WY Parallel DeltaNet **11.2×** `108.1 ms -> 9.63 ms` @ `T=256`; 10L QSA Q4KV **33.9–44.6×** dense `MPP32` and **10.1–10.3×** sparse `GQA8`; Fast MPP Indexer **11.0–13.1×**.)*

#### 2. Decode (255 tokens, `131,072` configured capacity, `Q4_0` KV Cache)
| Workload | Mode | Accept Rate | Avg Toks/Cycle | Wall TPS | GPU TPS | Engram Stall | Metal Alloc |
|---|---|---:|---:|---:|---:|---:|---:|
| `math_exact` *(EXACT 256/256 vs M=1)* | `dflash2_q4 K=7 SL=0` | 87.95% | **7.08** | **189.62** | **195.11** | 0.47 ms | 16.52 GB |
| `math_exact` *(EXACT 256/256 vs M=1)* | `dflash2_q4 K=5 SL=32k` | 88.09% | 5.31 | **189.15** | **195.96** | 0.73 ms | 16.52 GB |
| `math_long_2300` *(past 2048 ring wrap)* | `dflash2_q4 K=5 SL=32k` | 90.04% | 5.43 | **180.30** | **186.01** | — | 16.52 GB |
| `serve` multi-turn coding (cold 461 tok) | `dflash2_q4 K=3 SL=32k` | 84.26% | 3.53 | **158.70** | **166.35** | — | 16.52 GB |
| `code_edit` (Python refactor) | `mtp K=2 SL=32k` | 79.59% | 2.58 | **145.88** | **155.15** | 2.17 ms | 16.89 GB |
| `code_impl` (C++20 SPSC ring buffer) | `dflash2_q4 K=4 SL=32k` | 57.98% | 3.31 | **131.96** | **137.43** | — | 16.52 GB |
| `general` (prose) | `mtp K=2 SL=32k` | 60.17% | 2.20 | **123.30** | **131.35** | 2.89 ms | 16.89 GB |
| `general` (prose) | `dflash2_q4 K=3 SL=32k` | 40.53% | 2.20 | **98.48** | **103.66** | 2.23 ms | 16.52 GB |
| `general` (no speculation) | `none (M=1)` | — | 1.00 | **97.02** | **99.51** | 8.59 ms | 16.35 GB |

*(Pure 4-bit `qwen4_a3b_4bit_v2.q4m5` with `--kv-cache q4 --max-context 32768 --spec none` runs at `18.74 GB` unified residency, **93.35 tok/s wall / 96.25 tok/s GPU**.)*

#### 3. End-to-End Coding Agent (Pi CLI, `--thinking high`, 7.7K system+tools prompt, `DFlash2 Q4 K=3`)
- **Cold 7,712-token turn + tool call + formatted reply:** **`13.35s` total wall time** (`prefill_tps=830.12 tok/s` cold, `729.19 tok/s` tool continuation, `decode_wall_tps=133.51 tok/s` / `140.64 tok/s` GPU, `72.95%` accept, `3.19 tok/cycle`, `1.29 ms` Engram stall).
- **Follow-up Pi turn (2-slot host-RAM DFlash2-aware prefix checkpoint):** `7,686/7,710` tokens restored instantaneously — **`0.97s` total end-to-end latency**.

---

## Architecture Highlights

- **Metal 4.0 + Apple M5 Neural Accelerators:** Runtime-compiled `.metal` shaders via `MTL4Compiler` (`MTLLanguageVersion4_0` + `MetalPerformancePrimitives`), unified single-residency `MTLResidencySet` (zero OS re-wiring spikes), and reusable command-buffer encoding with `MTLSharedEvent` overlap.
- **Ultra-Fast Prefill Pipeline:** 4-stage Chunkwise WY Parallel Gated DeltaNet (`C=64`, state resident in MPP registers across all chunks), 8:1 GQA-tiled + `MPP32` QSA `Q4_0` FlashPrefill, tiled MPP indexer scoring, MPP dense `Q4_G64` projections (`18.5 TFLOPS`), and 4-stage zero-CPU-sync GPU grouped MoE prefill (`--prefill-chunk 512`).
- **DFlash2 Parallel Block Drafting (`M=1..8` Verify) & 4-Bit MTP:** Supports both official `incoai/Qwen4-35B-A3B-DFlash2` (`152 MB` Q4 / `536 MB` FP16 GPU prefix + CPU-only mmap `CandidateSelector` codebooks = `0 MB` GPU RAM + `20.97 MiB` fixed 2048-window KV cache, tapping `layer[20,24,28,32,36].attn_mix`) and official 4-bit MTP, with full `M=1..8` 1×-weight-read verification and exact DeltaNet/QSA/PLE rollback.
- **`Q4_0` Quantized QSA KV Cache (`6.40 KB/tok`):** 3.30× smaller than FP16 (`144 B`/head, `group_size=32`), keeping FP16 compressed indexer keys lossless up to 128K context.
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

# Run full GPU vs FP32 CPU reference parity suite (83/83 PASS, no checkpoint required)
./build/qwen4_m5 verify

# Optional: synthetic micro & macro benchmarks (no checkpoint required)
./build/qwen4_m5 bench
```

### 3. Download Official Checkpoints
Install `huggingface_hub` (`pip install huggingface_hub`) and download the official MLX 4-bit + 3-bit text checkpoints plus DFlash2 (and optionally MTP):

```sh
mkdir -p models

# Official 4-bit MLX checkpoint (dense layers + lossless Q4_G64 NVMe Engram + tokenizer)
hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir models/Qwen4-35B-A3B-4bit-text

# Official 3-bit MLX checkpoint (for hybrid Q3_G64 routed experts -> 128K ctx + drafter on 24 GB)
hf download mlx-community/Qwen4-35B-A3B-3bit --local-dir models/Qwen4-35B-A3B-3bit-text

# Official long-context DFlash2 drafter (790 MB BF16)
hf download incoai/Qwen4-35B-A3B-DFlash2 --local-dir models/Qwen4-35B-A3B-DFlash2

# Optional: official 4-bit MTP draft head (for --spec mtp)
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

# 3) Pack DFlash2 drafter (Q4_G64: 152 MB GPU + 0 MB GPU codebooks; or --mode f16: 536 MB GPU)
./build/pack_dflash2_qwen4 models/Qwen4-35B-A3B-DFlash2 \
  --mode q4 --out models/qwen4_a3b_dflash2_q4.q4m5
```

### 5. Run Standalone CLI

```sh
# DFlash2 (128K context, Q4_0 KV cache, WY DeltaNet + MPP QSA prefill)
python3 tools/run_a3b.py \
  --prompt "Write a clean Python interval merger with type annotations." \
  --weights models/qwen4_a3b_hybrid_q3e.q4m5 \
  --engram models/qwen4_a3b_4bit_v2.engram \
  --dflash2 models/qwen4_a3b_dflash2_q4.q4m5 \
  --spec dflash2 --draft-k 3 --shortlist 32768 \
  --kv-cache q4 --max-context 131072 --prefill-chunk 512 \
  --steps 256

# For historical throughput-mode settings, add --parallel-verify and use --draft-k 5 or 7,
# or --spec mtp --mtp models/qwen4_a3b_4bit_mtp.q4m5 --draft-k 2 for prose-heavy workloads.
```

### 6. Run OpenAI-Compatible Server (for Pi CLI / OpenAI Clients)

Start the local server (defaults to `hybrid_q3e.q4m5`, `dflash2_q4.q4m5`, `--draft-k 3`, `131,072` context, `Q4_0` KV cache, `--prefill-chunk 512`, and 2-slot host-RAM prefix checkpointing):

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
