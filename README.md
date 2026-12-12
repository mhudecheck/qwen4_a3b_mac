# Qwen4-35B-A3B Bare-Metal Metal 4 Engine for Apple Silicon (`qwen4_a3b_mac`)

A custom bare-metal C++20 / Objective-C++ / Metal 4 inference engine for **Qwen4-35B-A3B** (56.8B total parameters: 35B core MoE + 20.5B NVMe-streamed Engram) engineered for Apple Silicon **M5 Pro** (24 GiB unified memory, 307 GB/s LPDDR5X, Apple GPU Family 10 Neural Accelerators).

---

By default, draft acceptance uses the canonical single-token target (`verifier=greedy`) to preserve greedy token IDs. Pass `--parallel-verify` to enable the faster batched verifier. Floating-point rounding can change near-tie token selections across verification widths. [Technical review](wiki.md) · [Benchmark methodology](docs/BENCHMARKS.md) · [Release checks](docs/RELEASE_CHECKS.md)

## Benchmarks on Apple M5 Pro (307 GB/s)

### Current native Kitani profile on the M5 Pro

Measured on an M5 Pro with 24 GiB unified memory using the Pi coding profile, Q4 KV and a configured capacity of 262,144 tokens. Decode rates exclude prefill and include drafting, verification and rollback. [Measured Pi launch flags and 36-task benchmark](tools/coding_suite/README.md) · [Kitani setup](#kitani-qwen4-35b-a3b-uncensored)

| Native Pi run | 36 fresh-coding tasks, wall tok/s | Passing tok/s | Held-out wall tok/s | Executable checks |
|---|---:|---:|---:|---:|
| Packed DeltaNet, earlier peak | 182.41 | 144.75 | 180.34 | 31/36 |
| QSA comparison, row-major control | 177.86 | 141.15 | 175.12 | 31/36 |
| QSA comparison, packed projection | 179.78 | 142.67 | 176.74 | 31/36 |
| Packed QSA and tiled Neural Engine transfers at `b6dd040` | 171.71 | 136.27 | 170.37 | 31/36 |
| DFlash2 selector comparison, mapped rows | 176.68 | 140.21 | 173.11 | 31/36 |
| DFlash2 selector comparison, cached rows | 179.05 | 142.09 | 176.71 | 31/36 |
| Selector release at `ef61979` | 173.94 | 138.03 | 174.55 | 31/36 |
| Mixer comparison, serial rows | 172.21 | 136.67 | 171.15 | 31/36 |
| Mixer comparison, parallel rows | 175.15 | 138.99 | 174.55 | 31/36 |
| Two expert rounds, general kernel | 172.83 | 137.15 | 167.67 | 31/36 |
| Two expert rounds, specialized at 2–6 rows | 174.54 | 138.51 | 170.31 | 31/36 |
| Expert release at `17758c6` | 180.12 | 142.94 | 179.17 | 31/36 |
| [Audit release at `9b6ad69`](docs/BENCHMARKS.md#audit-release-on-the-m5-pro) | 176.12 | 139.76 | 174.44 | 31/36 |
| Paired input sums, control | 176.27 | 139.88 | 172.27 | 31/36 |
| Paired input sums, candidate | 177.10 | 140.55 | 174.28 | 31/36 |
| [Expert release at `717ed57`](docs/BENCHMARKS.md#routing-and-input-reuse-at-717ed57) | 179.08 | 142.12 | 175.27 | 31/36 |
| Two draft rounds, fresh commands | 173.08 | 137.35 | 169.26 | 31/36 |
| Two draft rounds, replay | 174.06 | 138.13 | 170.38 | 31/36 |
| [Native release at `aafb392`, first run](docs/BENCHMARKS.md#replaying-metal-commands-during-speculative-decoding) | 168.63 | 133.82 | 167.09 | 31/36 |
| [Native release at `aafb392`, repeat](docs/reference/draft-aafb392-repeat.csv) | 175.58 | 139.34 | 171.70 | 31/36 |
| [Strict release at `fe673c3`](docs/reference/strict-fe673c3.csv) | 175.64 | 139.38 | 174.35 | 31/36 |
| [Regular Pi draft at `8f0e319`](docs/reference/draft-distill-control.csv) | 180.59 | 143.31 | 178.70 | 31/36 |
| [Experimental joint fit](docs/reference/draft-distill-trial.csv) | 180.95 | 143.60 | 179.44 | 31/36 |
| [Mixed Q2/Q3/Q4 with rotation](docs/reference/precision-mixed.csv) | 135.86 | 67.89 | 123.65 | 24/36 |
| [Direct Q3 with three Q4 layers](docs/reference/precision-direct.csv) | 160.47 | 117.61 | 162.75 | 29/36 |
| [Mixed with grouped Q2 prefill](docs/reference/precision-grouped.csv) | 138.86 | 81.55 | 133.19 | 27/36 |
| [Restored Kitani at `36f0864`](docs/reference/precision-production.csv) | 145.75 | 115.66 | 149.82 | 31/36 |
| [Selector and narrow Q3, first control](docs/reference/exact-control.csv) | 177.64 | 140.97 | 171.25 | 31/36 |
| [Selector and narrow Q3, first trial](docs/reference/exact-trial.csv) | 179.31 | 142.30 | 173.71 | 31/36 |
| [Reverse order, control](docs/reference/reverse-control.csv) | 179.72 | 142.62 | 174.65 | 31/36 |
| [Reverse order, trial](docs/reference/reverse-trial.csv) | 180.51 | 143.25 | 175.01 | 31/36 |
| [Native release at `c18dada`](docs/reference/release-c18dada.csv) | 178.47 | 141.63 | 174.90 | 31/36 |
| [All 40 routed layers from BF16, Q3 with refitted draft](docs/reference/bf16-q3-refit.csv) | 180.08 | 140.70 | 175.29 | 28/36 |
| [Original Q3, restored](docs/reference/bf16-q3-control.csv) | 157.91 | 125.31 | 154.96 | 31/36 |
| [Original Q3, repeat](docs/reference/bf16-q3-repeat.csv) | 164.16 | 130.27 | 166.24 | 31/36 |
| [Full target, paired](docs/reference/target-head-full.csv) | 176.31 | 139.92 | 172.03 | 31/36 |
| [Screened target, paired, opt-in](docs/reference/target-head-screened.csv) | 186.12 | 147.71 | 182.54 | 31/36 |
| [Updated full verifier, cold](docs/reference/verifier-cold.csv) | 184.77 | 146.63 | 182.24 | 31/36 |
| [Updated full verifier, command reuse](docs/reference/verifier-reuse.csv) | 187.01 | 148.41 | 182.94 | 31/36 |
| [Paired verifier kernels, previous](docs/reference/kernels-control.csv) | 169.48 | 134.50 | 167.08 | 31/36 |
| [Paired verifier kernels, updated](docs/reference/kernels-trial.csv) | 172.84 | 137.16 | 173.27 | 31/36 |
| [Current release, full vocabulary](docs/reference/release-6d6f2b4.csv) | 173.06 | 137.34 | 165.64 | 31/36 |
| [Same release, approximate target screen](docs/reference/screen-6d6f2b4.csv) | 187.86 | 149.08 | 185.84 | 31/36 |

Packed mixer output and parallel QSA normalization improved wall throughput by [1.98% on the same worker](wiki.md#same-worker-verifier-kernel-comparison). Reusing verifier commands on fresh prompts gave [1.21% in a separate test](wiki.md#reusing-verifier-commands-across-fresh-prompts). [Measurements and release decision](wiki.md#release-assessment). The faster approximate head is opt-in with `--profile fast --approx-target-screen`. It matched all 36 replies here and can change answers on new prompts. The normal profile keeps full-vocabulary scoring.

The [two paired rounds](docs/BENCHMARKS.md#paired-decode-trials) averaged 178.67 → 179.91 wall tok/s **(+0.69%)**. Both preserved all 36 replies. Greedy draft scoring now stops at the confidence cutoff, codebook rows use four-way caching, and the Q3 expert gate/up kernel specializes for two to five verifier rows. Rollback queueing and matrix mixing stay experimental.

The [host timing runs](wiki.md#accounting-for-time-outside-the-gpu) measured 178.93 and 176.11 wall tok/s with all 36 production replies unchanged. An optional `"stop_after_code_block": true` request passed **32/36** including **9/12** held out with the original prompts. This separate response policy stops at the first complete closing fence. It has no directly comparable native decode rate. [Trials and instructions](tools/coding_suite/README.md#single-block-experiments)

Pi keeps the production native engine and original Kitani weights. [Direct BF16 packing](tools/precision/README.md) and [target-bound refitting](tools/draft_distill/README.md#refit-before-benchmarking-a-changed-target) preserved checkpoint size and reduced sampled reconstruction error, but the [full model trial](wiki.md#full-bf16-expert-conversion-and-draft-refit) lost three coding checks overall. The [mixed precision trials](docs/BENCHMARKS.md#mixed-expert-precision-on-real-weights) fell short on coding accuracy. The restored worker matched all 36 prior replies, including nine held-out passes. [Review and repeated measurements](wiki.md#real-checkpoint-trials-and-release-decision)

The [joint selector fit](docs/BENCHMARKS.md#joint-dflash2-selector-and-final-layer-fit) reproduced all 36 replies but needed 18 extra verification cycles. The 0.20% wall difference was inconclusive. Pi keeps the regular draft. [Selective fast math and an FP32 QSA matrix trial](docs/BENCHMARKS.md#selective-fast-math-and-fp32-matrix-projections) both lost coding checks and remain experimental.

The [first draft replay run](docs/reference/draft-aafb392.csv) and repeat reproduced all 36 replies, with a pooled rate of 172.04 wall tok/s. A cold 23,559-token coding check passed at 139.79 decode tok/s. Draft command reuse improved wall throughput by 0.57% in paired measurements (95% interval +0.12% to +0.97%). Rollback command reuse was slightly slower and remains experimental. The [screened target experiment](wiki.md#target-projection-and-verifier-scheduling) reached 186.12 wall tok/s on the original 36 prompts. Its shortlist can miss the full-vocabulary winner. [Code review](wiki.md)

Each earlier optimization was tested against its own control. Packing QSA inputs improved wall throughput by 1.08%, caching selector rows by 1.34%, parallel hyperconnection mixing by 1.70% and the routed expert specialization by 0.99%. The gains came from separate comparisons with identical replies within each pair. Passing throughput includes time spent on failed replies. All profiles passed 9 of 12 held-out checks. [Expert results](docs/BENCHMARKS.md#parallel-q3-expert-activation-and-scatter) · [Mixer results](docs/BENCHMARKS.md#parallel-hyperconnection-mixing) · [Per-task results](docs/reference/experts-17758c6.csv)

The expert release at `17758c6` passed the cold 23,559-token coding check at 147.21 decode tok/s with both Neural Engine projections active. Metal now reads committed draft rows directly from the original projection after a rejection. On complete 32-row calls, tiled transfers cut draft-context latency by 25.09% and Engram latency by 9.70%. The native suite at `fe673c3` passes 101/101 checks on each of seeds 0 through 3. The new rank reference uses double precision for the dot products and still requires exact token IDs. [Neural Engine results](docs/BENCHMARKS.md#tiled-neural-engine-transfers) · [Release checks](docs/RELEASE_CHECKS.md#current-m5-pro-results)

### Historical M5 Pro summary (`b1095d6`, `131,072` configured capacity, `Q4_0` KV)

Measured cleanly on Apple M5 Pro (16-core GPU, 24 GiB unified memory, macOS 26.6.2, Apple clang 21.0.0, CLT SDK 26.5, no thermal throttling recorded via `pmset -g therm`) with `qwen4_a3b_hybrid_q3e.q4m5` + `qwen4_a3b_4bit_v2.engram` + `--kv-cache q4 --max-context 131072 --prefill-chunk 512` (`unified_residency=1` throughout; **83/83 `verify` PASS across seeds 0–3**, `check_decode_parity.sh` PASS, `test-mtp-parity` PASS):

| Workload / Setup | Engine & Mode | RAM | Generation Speed | Prompt Processing (Prefill) |
|---|---|---:|---:|---:|
| **Structured Math (`--parallel-verify`, 128K cap)** | `hybrid_q3e` + DFlash2 Q4 `K=7 SL=0` + `Q4_0` KV | **24 GB** | **171.2 wall / 177.4 GPU tok/s** *(6.54 tok/c)* | **713–898 wall / 951–1,127 GPU tok/s** |
| **Coding Refactor (`--parallel-verify`, 128K cap)** | `hybrid_q3e` + 4-bit MTP `K=2` / DFlash2 `K=3` | **24 GB** | **127.1–132.3 wall / 132.7–141.0 GPU tok/s** | **713–898 wall / 951–1,127 GPU tok/s** |
| **General / Prose (`--parallel-verify`, 128K cap)** | `hybrid_q3e` + 4-bit MTP `K=2` / DFlash2 `K=3` | **24 GB** | **96.4–103.3 wall / 102.7–110.7 GPU tok/s** | **713–898 wall / 951–1,127 GPU tok/s** |
| **No Speculation (`M=1`, deterministic, 128K cap)** | `hybrid_q3e` + `Q4_0` KV + NVMe Engram | **24 GB** | **92.3–92.8 wall / 94.8–95.6 GPU tok/s** | **738–888 wall / 952–1,127 GPU tok/s** |
| **Default Greedy-Equivalent (`verifier=greedy`)** | `hybrid_q3e` + DFlash2 Q4 `K=3` *(exact `M=1` IDs)* | **24 GB** | **81.7–87.7 wall / 86.4–90.5 GPU tok/s** | **713–898 wall / 951–1,122 GPU tok/s** |

> **24 GiB RAM + NVMe Engram:** Async `pread` Engram prefetching overlaps Layer-2 table reads with GPU execution, adding only **`~0.68–3.07 ms` total stall across 255 generated tokens (`< 0.15%` overhead)** while keeping peak Metal allocation at **`16.52 GB` (`DFlash2 Q4`) / `16.89 GB` (`4-bit MTP`) at 128K capacity** (`unified_residency=1`, zero macOS wired-memory spikes).

For exact workload definitions, SHA-256 artifact hashes, repeatable commands, and the parity gate correction, see [Benchmark methodology](docs/BENCHMARKS.md) and [release checks](docs/RELEASE_CHECKS.md).

---

### Detailed Verified M5 Pro (24 GiB) Matrix (`b1095d6`)

#### 1. Prefill (Chunkwise WY Parallel DeltaNet + 8:1 GQA/MPP32 QSA + M5 MPP Dense/MoE, `--prefill-chunk 512`)
| Prompt Tokens | Chunk | Draft Model | Wall `prefill_tps` | GPU `prefill_tps` | Metal Alloc | Unified |
|---:|---:|---|---:|---:|---:|:---:|
| 1,024 | 512 | `none` | **737.62 tok/s** | **1,127.05 tok/s** | 16.35 GB | `1` |
| 1,024 | 512 | `dflash2_q4` | **713.16 tok/s** | **1,122.14 tok/s** | 16.52 GB | `1` |
| 4,096 | 512 | `none` | **887.70 tok/s** | **1,037.78 tok/s** | 16.35 GB | `1` |
| 4,096 | 512 | `dflash2_q4` | **898.46 tok/s** | **1,033.31 tok/s** | 16.52 GB | `1` |
| 7,712 | 512 | `none` | **883.80 tok/s** | **952.46 tok/s** | 16.35 GB | `1` |
| 7,712 | 512 | `dflash2_q4` | **877.99 tok/s** | **950.77 tok/s** | 16.52 GB | `1` |

*(Standalone kernel speedups vs. naive prefill: 30L WY Parallel DeltaNet **11.2×** `108.1 ms -> 9.63 ms` @ `T=256`; 10L QSA Q4KV **33.9–44.6×** dense `MPP32` and **10.1–10.3×** sparse `GQA8`; Fast MPP Indexer **11.0–13.1×**.)*

#### 2. Decode (`255` decoded tokens, `131,072` configured capacity, `Q4_0` KV Cache, `--prefill-chunk 512`)
| Workload (Prompt Len) | Mode & Verifier | Accept Rate | Avg Toks/Cycle | Wall TPS | GPU TPS | Engram Stall | Metal Alloc |
|---|---|---:|---:|---:|---:|---:|---:|
| `math` (`55` tok) | `dflash2_q4 K=7 SL=0` (`--parallel-verify`) | 79.12% | **6.54** | **171.18** | **177.43** | 0.68 ms | 16.52 GB |
| `math` (`55` tok) | `dflash2_q4 K=5 SL=32k` (`--parallel-verify`) | 68.64% | 4.40 | **151.72** | **157.85** | 1.06 ms | 16.52 GB |
| `math` (`55` tok) | `dflash2_q4 K=3 SL=32k` (`greedy`, 256/256 exact) | 77.39% | 3.31 | **87.65** | **90.52** | 6.13 ms | 16.52 GB |
| `math` (`55` tok) | `none (M=1)` | — | 1.00 | **92.35** | **94.84** | 5.01 ms | 16.35 GB |
| `code_edit` (`107` tok) | `mtp K=2 SL=32k` (`--parallel-verify`) | 74.51% | 2.48 | **132.29** | **140.97** | 2.69 ms | 16.89 GB |
| `code_edit` (`107` tok) | `dflash2_q4 K=3 SL=32k` (`--parallel-verify`) | 62.17% | 2.87 | **127.13** | **132.69** | 1.74 ms | 16.52 GB |
| `code_edit` (`107` tok) | `none (M=1)` | — | 1.00 | **92.32** | **94.91** | 5.06 ms | 16.35 GB |
| `code_impl` (`47` tok) | `dflash2_q4 K=4 SL=32k` (`--parallel-verify`) | 45.56% | 2.80 | **109.16** | **114.20** | 1.64 ms | 16.52 GB |
| `general` (`35` tok) | `mtp K=2 SL=32k` (`--parallel-verify`) | 46.95% | 1.93 | **103.29** | **110.74** | 3.07 ms | 16.89 GB |
| `general` (`35` tok) | `dflash2_q4 K=3 SL=32k` (`--parallel-verify`) | 40.94% | 2.22 | **96.39** | **102.69** | 2.93 ms | 16.52 GB |
| `general` (`35` tok) | `none (M=1)` | — | 1.00 | **92.81** | **95.60** | 5.19 ms | 16.35 GB |
| `general` (`35` tok) | `dflash2_q4 K=3 SL=32k` (`greedy`, exact `M=1`) | 33.07% | 1.98 | **81.67** | **86.44** | 4.54 ms | 16.52 GB |

#### 3. `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` (`262,144` / `256K` capacity, `--requant-q3-experts`, `Q4_0` KV, `chunk=512`, `unified_residency=1`)
Packed directly from `alexcovo/Qwen4-35B-A3B-OBLITERATED-MLX-4bit-text` via `./build/pack_mlx_qwen4 --requant-q3-experts --norm-topk-prob` (`15.43 GB` GPU + `11.52 GB` NVMe Engram):

| Workload / Prompt Len | Mode & Verifier | Accept Rate | Tok/Cycle | Prefill / Decode Wall TPS | GPU TPS | Metal Alloc |
|---|---|---:|---:|---:|---:|---:|
| Prefill `1,024` / `4,096` / `7,712` tok | `dflash2_q4` (`chunk=512`) | — | — | **415 / 903 / 884 tok/s** | **1,146 / 1,040 / 953 tok/s** | 17.36 GB |
| `math` (`55` tok, 255 decoded) | `dflash2_q4 K=5 SL=32k` (`--parallel-verify`) | 76.81% | **4.81** | **167.08 tok/s** | **173.32 tok/s** | 17.36 GB |
| `code_edit` (`107` tok, 255 decoded) | `dflash2_q4 K=3 SL=32k` (`--parallel-verify`) | 65.50% | **2.97** | **132.80 tok/s** | **138.75 tok/s** | 17.36 GB |
| `code_edit` (`107` tok, 255 decoded) | `mtp K=2 SL=32k` (`--parallel-verify`) | 71.77% | 2.43 | **132.34 tok/s** | **140.75 tok/s** | 17.81 GB |
| `general` (`35` tok, 255 decoded) | `mtp K=2 SL=32k` (`--parallel-verify`) | 45.87% | 1.92 | **104.21 tok/s** | **111.17 tok/s** | 17.81 GB |
| `general` / `math` (`M=1`) | `none (M=1)` | — | 1.00 | **94.55–94.58 tok/s** | **96.78–97.03 tok/s** | 17.19 GB |

#### 4. End-to-End Coding Agent (Pi CLI, `--thinking high`, 7.7K system+tools prompt, `--parallel-verify`)
- **4-hour live Pi session (up to `113,597` live context tokens):** Sustained `478–830 tok/s` prefill and `85–134 tok/s` decode with zero OOMs, including a `27,830`-token prefill at `762.1 tok/s` followed by a `5,656`-token generation at `123.2 tok/s` wall / `128.2 tok/s` GPU (`40.96 ms` total Engram stall).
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

# Run the GPU numerical and regression checks without a checkpoint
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

# 2b) Or pack any single 4-bit MLX fine-tune (e.g. OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) directly to hybrid Q3_G64 experts + Q4_G64 dense + NVMe Engram:
hf download alexcovo/Qwen4-35B-A3B-OBLITERATED-MLX-4bit-text --local-dir models/Qwen4-35B-A3B-OBLITERATED-4bit-text
./build/pack_mlx_qwen4 --requant-q3-experts --norm-topk-prob \
  models/Qwen4-35B-A3B-OBLITERATED-4bit-text \
  models/qwen4_a3b_obliterated_hybrid_q3e.q4m5 \
  models/qwen4_a3b_obliterated_4bit.engram

# 3) Pack DFlash2 drafter (Q4_G64: 152 MB GPU + 0 MB GPU codebooks; or --mode f16: 536 MB GPU)
./build/pack_dflash2_qwen4 --mode q4 models/Qwen4-35B-A3B-DFlash2/model.safetensors \
  models/qwen4_a3b_dflash2_q4.q4m5
```

For a fitted group-bias adapter, pass the original Q4 draft, its projected-vocabulary screen and the fitted NumPy archives to `tools/pack_draft_biases.py`. Use keys such as `0q` for the layer-zero query projection and `4d` for the final layer's down projection. Each array contains one additive bias offset per output channel and 64-weight input group.

```sh
python3 tools/pack_draft_biases.py \
  --draft original.q4m5 --screen original.q4ds --offsets fitted-biases.npz \
  --output-draft fitted.q4m5 --output-screen fitted.q4ds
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

# Pass --parallel-verify for full batched speculative throughput (127–177+ tok/s; --draft-k 5 or 7 on math/code,
# or --spec mtp --mtp models/qwen4_a3b_4bit_mtp.q4m5 --draft-k 2 for prose-heavy workloads).
```

### 6. Run OpenAI-Compatible Server (for Pi CLI / OpenAI Clients)

For the measured Pi configuration, install the Kitani hybrid pack, fitted Q4 draft and its matching screen, syntax prior and both Neural Engine packages described in the [review](wiki.md). Run one listener on the 24 GiB M5 Pro.

```sh
python3 -u tools/serve_openai.py --profile fast
# From a second terminal
curl http://127.0.0.1:8080/health
```

The preset sets seven proposals, parallel and consistent verification, matrix DeltaNet, confidence 0.45, prompt lookup 128 and greedy sampling. Explicit options override these values. Missing artifacts stop startup. The standard profile keeps the previous CLI defaults, including three proposals. Both profiles use a 512-token prefill chunk by default. A Metal timeout before output can reduce the chunk for **one retry**. The next request uses the configured chunk.

The adapter accepts Content-Length or chunked request bodies up to 32 MiB. A text stop cancels generation. Keep the connection open for the reply, as a clean TCP write-side close signals cancellation on non-streamed requests.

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
        "supportsReasoningEffort": true,
        "supportsUsageInStreaming": true,
        "maxTokensField": "max_tokens",
        "supportsReasoningReplay": true
      },
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "name": "Qwen4-35B-A3B (Metal 4 M5)",
          "reasoning": true,
          "thinkingLevelMap": {"off": "none"},
          "input": ["text"],
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
          "contextWindow": 262144,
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

### Optional quantization experiment

Pass `--mse` to `build/pack_mlx_qwen4 --requant-q3-experts` to try 16 clipping ratios per group of 64 source weights. For the 34 BF16 Kitani projections, run `python3 tools/pack_kitani_qwen4.py --mse --output models/kitani_projection_mse.q4m5`. Both options preserve the existing on-disk formats. Keep experimental packs separate from the fast profile. Its verified hybrid base takes already-quantized MLX 3-bit experts directly. [Reconstruction tests and scope](docs/BENCHMARKS.md#optional-clipping-during-packing)

### Kitani Qwen4-35B-A3B-Uncensored

The Metal engine supports text generation with [Kitani's checkpoint](https://huggingface.co/kitaniai/Qwen4-35B-A3B-Uncensored/tree/850b985a8b6cdad6f2637dcffaa2f8d1dd6e8ce9). The packer starts with the hybrid Q3-expert pack from step 4, verifies its SHA-256, downloads the 34 changed BF16 projections (306 MiB), checks each SHA-256, and writes them in the engine's Q4_G64 format. The resulting checkpoint uses the existing v2 Engram and tokenizer. Packing requires Python with NumPy.

```sh
python3 tools/pack_kitani_qwen4.py
python3 -u tools/serve_openai.py --parallel-verify \
  --weights models/qwen4_a3b_kitani_uncensored_hybrid_q3e.q4m5 \
  --draft-k 7 --min-draft-confidence 0.4 --prompt-lookup-width 64 \
  --temp 0 --presence-penalty 0 --repeat-penalty 1
```

These settings use greedy decoding and can verify long spans of existing code during edits. Requests can override the sampling settings. [Coding benchmarks](docs/BENCHMARKS.md#verifying-code-copied-from-the-prompt)

For Pi, add a model to the `local-qwen4` provider above using the same capabilities and context window, with ID `qwen4-35b-a3b-kitani-uncensored` and name `Kitani Qwen4-35B-A3B-Uncensored`. Start the Kitani server on the provider's port, then run:

```sh
pi --provider local-qwen4 --model qwen4-35b-a3b-kitani-uncensored
```

The baseline Pi coding profile verifies up to 128 copied tokens at a time and uses the dedicated Neural Engine for target Engram and DFlash2 context projections. It uses GPU SIMD matrices for seven- and eight-row DeltaNet projections. Generate the two checkpoint-specific Core ML packages and the coding token list once. [Package export commands](docs/BENCHMARKS.md#dedicated-neural-engine-during-generation)

```sh
python3 tools/make_draft_shortlist.py \
  --tokenizer models/Qwen4-35B-A3B-4bit-text/tokenizer.json \
  --output models/qwen4_a3b_coding_syntax_2048.ids
python3 -u tools/serve_openai.py --parallel-verify --matrix-delta-verify \
  --weights models/qwen4_a3b_kitani_uncensored_hybrid_q3e.q4m5 \
  --draft-k 7 --min-draft-confidence 0.4 --prompt-lookup-width 128 \
  --draft-shortlist-prior models/qwen4_a3b_coding_syntax_2048.ids \
  --ane-ple models/qwen4_a3b_kitani_ple.mlpackage --ane-min-rows 128 \
  --ane-draft-context models/qwen4_a3b_dflash2_context.mlpackage \
  --temp 0 --presence-penalty 0 --repeat-penalty 1
```

The server also accepts `--consistent-verify` to use common router and DeltaNet arithmetic across two through eight verifier rows, with scalar QSA verification. Add `--draft-screen models/qwen4_a3b_kitani_draft_screen.q4ds` to use the projected vocabulary for greedy DFlash2 requests. The catalog is local to the target vocabulary and draft checkpoint it was fitted with. Sampling continues to use the configured draft shortlist. [Verifier and vocabulary benchmarks](docs/BENCHMARKS.md#dynamic-draft-vocabulary-with-a-projected-head)

Use the packer with an existing NumPy array of DFlash2 head inputs collected from representative training requests. It uses MLX and NumPy and fits the final dimension of 2,048 channels.

```sh
python3 tools/pack_draft_screen.py \
  --weights models/qwen4_a3b_kitani_uncensored_hybrid_q3e.q4m5 \
  --draft models/qwen4_a3b_dflash2_q4.q4m5 \
  --activations draft-head-activations.npy \
  --output models/qwen4_a3b_kitani_draft_screen.q4ds
```

### ISTA-DASLab GSQ-RCO GGUF

The native server loads Q4M5 checkpoints. The published mixed-format GSQ-RCO GGUF has no native loader or kernels for its IQ formats in this release. [Archived comparison on M5 Pro](docs/GSQ_RCO.md)

---

## Repository Layout

- `include/qwen4/` — Core engine, Metal 4 runtime, Q4M5 checkpoint format, and Engram streamer headers
- `src/` — Engine and sequence management (`engine.mm`), checkpoint loading (`q4m5_loader.mm`), target verification (`spec_verify.mm`), draft encoders (`dflash2.mm` and `mtp.mm`), Metal 4 runtime (`metal4_runtime.mm`), CLI (`main.cpp`), FP32 CPU reference (`cpu_ref.cpp`), NVMe Engram streamer (`engram_streamer.cpp`)
- `shaders/` — Metal 4.0 compute shaders (`common.metal`, `deltanet_kernels.metal`, `qsa_kernels.metal`, `moe_kernels.metal`, `ple_engram_kernels.metal`, `dflash2_kernels.metal`)
- `tools/` — Checkpoint packers (`pack_mlx_qwen4.cpp`, `pack_mtp_qwen4.cpp`, `pack_dflash2_qwen4.cpp`, `pack_qwen4.py`), CLI runner (`run_a3b.py`), OpenAI server (`serve_openai.py`)
- `docs/` & `reference/` — Architecture references and design review notes
