# Direct BF16 expert conversion for the native Q3 engine

This workflow changes the two routed expert tensors in each of the 40 layers. The base supplies the original dense weights, shared experts, router, embeddings, language head and Q4M5 directory. The new routed weights come from the pinned Kitani BF16 shards. The packer reads no quantized expert values from the base. Its output has the same size, offsets, normalized routing flag, interleaved gate/up rows and 28-byte Q3_G64 groups as production.

## Calibration and fitting

The standalone `collect_hessian` binary captures grouped FP16 activations before gate/up and after SwiGLU. It sums squared activations by layer, expert and input channel in FP64. The statistic approximates the **diagonal** of the uncentered input second moment. Correlations between different channels are omitted. A 64-channel group with zero activation mass uses the pooled diagonal of the same layer and projection. If the pool is empty, conversion stops.

Each group minimizes the sum of squared reconstruction errors weighted by these activation moments. The fitter evaluates min/max rounding, multiple clipping candidates and alternating code, scale and bias updates. It evaluates stored FP16 metadata during the search. The NEON code vectorizes across candidates to preserve the order of each reduction. The scalar path is available to the tests. This is calibration-aware clipping with a diagonal objective. It does not perform full-Hessian GPTQ error propagation.

## Reproduce a full pack

Use Python 3.12 with NumPy, Apple Clang and a supported M5 system. The source files need about 60 GiB of disk space. Also allow room for a new Q4M5 checkpoint, the fitted draft and local training records. The additional storage is offline. Keep only one full model resident during capture and serving. Use original [training tapes](../draft_distill/README.md#capture-a-new-corpus) for activation calibration. The calibration reader ignores the validation split.

```sh
set -eu
work=$(mktemp -d)
mkdir "$work/bf16"
base=models/qwen4_a3b_kitani_uncensored_hybrid_q3e.q4m5
engram=models/qwen4_a3b_4bit_v2.engram
tapes=build/draft-tapes
target="$work/bf16-all.q4m5"
make -j4 build/collect_hessian build/qwen4_draft_collect all
# Run this step at an idle boundary with the serving worker stopped.
python3.12 -B tools/precision/calibrate.py "$base" "$engram" "$tapes" "$work/diag" --all-layers
# The remaining offline steps need no GPU.
for i in $(seq 0 39); do
    python3.12 -B tools/precision/fetch_layer.py "$i" "$work/bf16/layer$i.safetensors"
done
python3.12 -B tools/precision/uniform_q3.py --base "$base" --source "$work/bf16" \
    --hessian "$work/diag" --jobs 8 --output "$target" > "$work/pack.log"
python3.12 -B tools/precision/audit_q3.py --base "$base" --target "$target" \
    --source "$work/bf16" --hessian "$work/diag" > "$work/reconstruction.csv"
```

On this Mac the Python 3.12 installer lacked a default CA bundle. Setting `SSL_CERT_FILE=/etc/ssl/cert.pem` used the system trust bundle for the downloads.

The downloader checks HTTP ranges and the pinned tensor shapes and publishes a layer only after receiving all its bytes. You can run the fetch loop in another process and pass `--wait-seconds 600` to the packer. It processes complete shards as they arrive. Each conversion logs the source and both output hashes. Before publishing, it reads back all packed expert bytes, compares the full directory and checks all other bytes, including padding. An incomplete or invalid run leaves no published checkpoint.

The independent audit samples four row pairs in each of the 80 tensors for **each expert** with seed 20261211. It reconstructs FP32 values directly from the Q3 bytes and checks them against BF16 in source row order. It reports MSE, mean row cosine and the raw sum of calibration-weighted squared differences. Combine the weighted sums before calculating percentage changes. This measures reconstruction on calibration statistics. It cannot predict the executable coding score.

## Target changes require a new DFlash2 fit

Before the first coding benchmark, [collect fresh teacher tapes, fit DFlash2 and verify the live pair](../draft_distill/README.md#refit-before-benchmarking-a-changed-target). Use a fresh directory distinct from the calibration tapes. The screen and language head can remain compatible with a different expert pack. The refit receipt checks the entire target SHA-256 as well as the draft, screen, selected epoch and training corpus. Use the ordinary native worker for the measured run. Keep the deployed profile until response quality and throughput are established.

The separate [precision experiments](https://github.com/mhudecheck/qwen4_a3b_mac/tree/perf/sota-integration/tools/precision) include Q2, Q4 and FWHT. These require the corresponding experimental engine.
