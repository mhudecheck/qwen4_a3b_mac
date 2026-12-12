# Measuring expert precision on the M5 Pro

Use this procedure to reproduce the [mixed expert trials](../../docs/BENCHMARKS.md#mixed-expert-precision-on-real-weights). The standard Pi worker uses the original Kitani hybrid. The profiler is a separate executable. Only the profiler can replace individual layers and request logits for every position. It needs exclusive access to the model's working memory on a 24 GiB M5 Pro. Stop the serving worker at an idle boundary before profiling. Keep at least 135 GB of free scratch space for the files below, in addition to the local MLX models, Kitani pack and Engram file.

## Direct activation-weighted BF16 conversion

The new [CPU packer](pack_bf16.py) takes the two BF16 expert planes for each selected layer directly from [pinned Kitani shards](fetch_layer.py). The [native converter](bf16_gsq.cpp) fits affine codes by weighted coordinate descent against original BF16 values. It evaluates half-precision scales and biases on every trial, starts with min/max rounding and keeps the fit with the smallest weighted error per group. It supports Q2_G64, Q3_G64 and Q4_G128. Unselected layers stay in their original packed Q3 form. The baseline must use interleaved gate/up rows and unrotated down projections. No additional Walsh-Hadamard rotation is applied.

For the layer-zero comparison, use a fresh output directory, a local [training tape collection](../draft_distill/README.md#capture-a-new-corpus), Python 3.12 with NumPy, and the standard Kitani model files. Allow about 18 GB of scratch for the BF16 pair, estimated diagonals and resulting checkpoint. Run the activation capture alone on the GPU, at a request boundary with the server stopped.

```sh
set -eu
work=$(mktemp -d)
mkdir "$work/bf16"
kitani=models/qwen4_a3b_kitani_uncensored_hybrid_q3e.q4m5
tapes=build/draft-tapes
make -j4 build/collect_hessian
python3.12 -B tools/precision/fetch_layer.py 0 "$work/bf16/layer0.safetensors"
python3.12 -B tools/precision/calibrate.py "$kitani" models/qwen4_a3b_4bit_v2.engram "$tapes" "$work/diag" --layer 0
python3.12 -B tools/precision/pack_bf16.py --base "$kitani" --source "$work/bf16" \
  --hessian "$work/diag" --layers 0=q3 --jobs 8 --output "$work/bf16-l0.q4m5"
```

The collector accumulates squared gate/up inputs and post-SwiGLU down inputs by routed expert using training prompts only. The packer pools the same input channels across experts in the same layer for any group without activation mass. It refuses a missing diagonal, a completely unobserved group, truncated shards and nonfinite data. The resulting checkpoint replaces only the routed tensors named in `--layers`. Run the full coding suite with the same draft and screen before considering a switch. The fitting objective is a diagonal approximation to activation error, and lower error provides no guarantee of higher coding accuracy.

### Precision restrictions

The ordinary allocator defaults to at least Q3. Layers 20 through 39 and the five zero-based DFlash2 tap layers 20, 24, 28, 32 and 36 always require Q3 or better on this path. A Q2 proposal for earlier layers requires measured insensitivity of each layer and verification of all proposed Q2 layers together. Supply the report to the allocator with `--joint-verification` and to the direct packer with `--verification`. The report must contain the exact `layers` map, identical sorted `insensitive` and `joint_q2` lists, a positive `rows` count, a successful `passed` flag, measured `joint_kl` and its prespecified `max_kl` limit. The allocator checks all 40 assignments. The direct packer checks the selected replacements. The tools validate the report's fields but cannot establish the provenance of an externally supplied measurement.

## Archived MLX comparison

The remainder reproduces the older MLX experiments only. The `--archived-unconstrained` planner switch deliberately restores their unrestricted ranking. Do not use that switch for a deployment plan.

### Rebuild the three uniform layouts

Run from the repository root in one shell. The reference and both alternatives rotate each routed down projection by the normalized 512-point Walsh-Hadamard transform. They all start from the same MLX4 source. Q2 and Q3 use clipped quantization. The separate Python Hessian experiment in [gsq_fwht_quant.py](../gsq_fwht_quant.py) does not supply these weights.

```sh
set -eu
make -j4 all build/profile_moe build/pack_mlx_qwen4
work=$(mktemp -d)
kitani=models/qwen4_a3b_kitani_uncensored_hybrid_q3e.q4m5
mlx4=models/Qwen4-35B-A3B-4bit-text
mlx3=models/Qwen4-35B-A3B-3bit-text
for q in q2 q3 q4
do
  python3 -c 'import json,sys; print(json.dumps({"layers": dict.fromkeys(map(str, range(40)), sys.argv[1])}))' "$q" > "$work/$q.json"
  build/pack_mlx_qwen4 --layer-precision-map "$work/$q.json" \
    --fwht-moe-down --clip-q3 --norm-topk-prob --skip-engram "$mlx4" "$work/$q.q4m5"
done
python3 -B tools/precision/kitani.py "$kitani" "$work/q4.q4m5" "$work/kitani-q4.q4m5"
```

The overlay copies only the 34 named projections from the existing Kitani pack. It requires compatible layouts and compares every other non-expert tensor byte for byte. It publishes the file only after validation and refuses to overwrite an existing output. The recorded SHA-256 of the 34 concatenated projections in name order was `bce45a494545ba3c00857dbc375a3c6e1d2311f92e2177b8ff2f75c499822cd7`.

### Measure and allocate

[Three independent prefixes](prompts.py) give 178 positions. Each line contains 24 to 128 token IDs. The [profiler](profile.hpp) resets state between prefixes, uses the Q4 reference for all other layers and measures mean KL divergence over all 248,320 vocabulary logits. It also counts winner changes. It reruns the first prefix before and after the sweep and requires exact teacher logits. Check the exit code before using the JSON.

```sh
python3 -B tools/precision/prompts.py > "$work/prompts.ids"
build/profile_moe "$work/kitani-q4.q4m5" models/qwen4_a3b_4bit_v2.engram \
  "$work/q2.q4m5" "$work/q3.q4m5" "$work/prompts.ids" > "$work/sensitivity.json"
python3 -B tools/rco_alloc.py --archived-unconstrained --sensitivity-json "$work/sensitivity.json" \
  --budget-gib 15.2 --output "$work/map.json"
```

For an offline replay, use [the recorded scores](../../docs/reference/precision-sensitivity.json) as the allocator input. The published sweep used `94bfd76` before grouped Q2 prefill. Different arithmetic can change scores. Use [the frozen assignment](../../docs/reference/precision-map.json) to repeat the same weight comparison. The allocator reserves 1,850 MiB for dense weights and headroom. The trial used no extra active-bandwidth cap. The estimate excludes other serving allocations like cache, draft and working buffers. Per-expert DPA maps are research outputs and the packer rejects them.

### Pack and evaluate

```sh
build/pack_mlx_qwen4 --layer-precision-map "$work/map.json" \
  --fwht-moe-down --clip-q3 --norm-topk-prob --skip-engram "$mlx4" "$work/mixed.q4m5"
build/pack_mlx_qwen4 --layer-precision-map docs/reference/precision-direct-map.json \
  --hybrid-q3-experts "$mlx3" --norm-topk-prob --skip-engram "$mlx4" "$work/direct.q4m5"
for name in mixed direct
do
  python3 -B tools/precision/kitani.py "$kitani" "$work/$name.q4m5" "$work/kitani-$name.q4m5"
done
```

The [second map](../../docs/reference/precision-direct-map.json) promotes the three layers with the largest measured Q3 divergences. This is a heuristic because this variant preserves native MLX3 experts on all other layers and omits rotation throughout. It changes 216 MiB of expert storage relative to production.

Use [the coding profile](../coding_suite/README.md#measure-the-running-profile) with a single worker. Replace the weights argument with the chosen Kitani output and set `--model-id qwen4-35b-a3b-kitani-uncensored` for the benchmark client. Use a fresh CSV and omit `--compare` for deliberately changed weights. Rebuild each revision with its own matching shader sources when comparing kernels. Restore the original profile after the trial. Require the full coding suite and held-out checks before promotion.
