# Qwen4-35B-A3B Bare-Metal Metal 4 Engine for Apple Silicon (`qwen4_a3b_mac`)

A custom bare-metal C++20 / Objective-C++ / Metal 4 inference engine for **Qwen4-35B-A3B** (56.8B total parameters: 35B core MoE + 20.5B NVMe-streamed Engram) engineered specifically for Apple Silicon **M5 Pro** (24 GiB unified memory, 307 GB/s LPDDR5X, Apple GPU Family 10 Neural Accelerators).

## Key Features

- **Bare-Metal Metal 4 + Apple M5 GPU Neural Accelerators (`mpp::tensor_ops::matmul2d`)**:
  - Runtime-compiled Metal 4.0 shaders (`MTL4Compiler`, `MTLLanguageVersion4_0`, `MetalPerformancePrimitives`).
  - Zero-spike single unified `MTLResidencySet` design keeping active GPU working set comfortably under macOS's `19.07 GB` ceiling (`16.89 GB` at **128K context**!).
- **Full Qwen4-35B-A3B Architecture**:
  - 40 layers (30 Gated DeltaNet + 10 Qwen Sparse Attention), 4-stream Hyper-Connections, Top-8 routed over 256 experts + shared expert, untied 248,320-vocab LM head.
  - Layer-2 **PLE + 20.5B NVMe Engram** async `pread` streamer (`~2.2 ms` total stall across 255 tokens — `< 0.1%` overhead on 24 GiB RAM!).
- **`Q4_0` Quantized QSA KV Cache (`6.40 KB/tok`, 3.30× smaller than FP16)**:
  - Scales context window from `10K` up to **`131,072` (`128K`) tokens** on a 24 GiB M5 Pro with lossless FP16 compressed indexer keys.
- **Hybrid `Q3_G64` Routed Experts + `Q4_G64` Dense (`15.43 GB` GPU weights)**:
  - Frees `3.02 GB` over pure 4-bit (`18.74 GB`), allowing full 4-bit official MTP (or DFlash2) + 128K context in unified residency.
- **Batched Speculative Verification + Prefix Checkpointing + OpenAI / Pi CLI Server**:
  - 1×-weight-read batched speculative verification with deduplicated MoE, ping-pong DeltaNet rollback, ring-buffer QSA rollback, and 32K lossless shortlist.
  - OpenAI-compatible SSE streaming server ([tools/serve_openai.py](tools/serve_openai.py)) with `<think>` reasoning streaming, Qwen4 native XML tool-call parsing, and 2-slot host-RAM prefix checkpointing (`< 1s` cached multi-turn latency).

## Verified M5 Pro (24 GiB) Benchmarks

Measured on Apple M5 Pro (16-core GPU, 24 GiB unified memory, `hybrid_q3e.q4m5` + `v2.engram` + full 4-bit `4bit_mtp.q4m5` + `--kv-cache q4`, `unified_residency=1`, 0 spikes):

| Context | Mode | Workload | Wall TPS | GPU TPS | Metal Alloc |
|---:|---|---|---:|---:|---:|
| 131,072 (128K) | `spec=none` (`M=1`) | General | **97.02 tok/s** | 99.51 tok/s | 16.35 GB |
| 131,072 (128K) | `spec=mtp` (`k=2`) | General | **123.30 tok/s** | 131.35 tok/s | 16.89 GB |
| 131,072 (128K) | `spec=mtp` (`k=2`) | Code Edit | **145.88 tok/s** | 155.15 tok/s | 16.89 GB |
| 65,536 (64K) | Prefill (`1,024` tok, `chunk=256`) | M5 MPP | **529.89 tok/s** | 614.53 tok/s | 16.43 GB |
| 131,072 (128K) | Prefill (`4,096` tok, `chunk=256`) | M5 MPP | **410.08 tok/s** | 427.61 tok/s | 16.89 GB |

*(Wave 1 upgrades in progress: Chunkwise WY Parallel DeltaNet + 8:1 GQA-tiled MPP QSA prefill (`11–44×` kernel speedups) and `DFlash2` parallel 7-token block drafting (`M=8` verify).)*

## Build & Verify

Requires an Apple Silicon Mac (M5 Pro recommended) with macOS 26+ and Command Line Tools SDK 26.4+. Run from the repository root:

```sh
make -j
./build/qwen4_m5 verify    # 80/80 Metal 4 vs FP32 CPU reference parity tests
./build/qwen4_m5 bench     # Synthetic micro & macro benchmarks (no checkpoint required)
```

## Packing Checkpoints & Running

```sh
# Build packers
make build/pack_mlx_qwen4 build/pack_mtp_qwen4 build/pack_dflash2_qwen4

# Pack hybrid Q3_G64 experts + Q4_G64 dense checkpoint from official MLX checkpoints
./build/pack_mlx_qwen4 models/Qwen4-35B-A3B-4bit-text \
  --hybrid-q3-experts models/Qwen4-35B-A3B-3bit-text \
  --norm-topk-prob --skip-engram \
  --weights models/qwen4_a3b_hybrid_q3e.q4m5

# Run standalone generation (128K context, Q4_0 KV cache, full 4-bit MTP)
python3 tools/run_a3b.py --prompt "Explain Metal 4 residency sets concisely." \
  --weights models/qwen4_a3b_hybrid_q3e.q4m5 \
  --mtp models/qwen4_a3b_4bit_mtp.q4m5 \
  --spec mtp --draft-k 2 --kv-cache q4 --max-context 131072 --prefill-chunk 256

# Start OpenAI-compatible HTTP server for Pi / OpenAI clients (http://127.0.0.1:8080/v1)
python3 -u tools/serve_openai.py
```

## Repository Layout

- `include/qwen4/` — Core engine, Metal 4 runtime, Q4M5 checkpoint format, and Engram streamer headers
- `src/` — Engine (`engine.mm`), Metal 4 runtime (`metal4_runtime.mm`), CLI (`main.cpp`), FP32 CPU reference (`cpu_ref.cpp`), NVMe Engram streamer (`engram_streamer.cpp`)
- `shaders/` — Metal 4.0 compute shaders (`common.metal`, `deltanet_kernels.metal`, `qsa_kernels.metal`, `moe_kernels.metal`, `ple_engram_kernels.metal`, `dflash2_kernels.metal`)
- `tools/` — Checkpoint packers (`pack_mlx_qwen4.cpp`, `pack_mtp_qwen4.cpp`, `pack_dflash2_qwen4.cpp`, `pack_qwen4.py`), CLI runner (`run_a3b.py`), OpenAI server (`serve_openai.py`)
- `docs/` & `reference/` — Architecture references and design review notes
