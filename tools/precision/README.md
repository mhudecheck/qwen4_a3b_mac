# Measuring expert precision on the M5 Pro

Use this procedure to reproduce the [mixed expert trials](../../docs/BENCHMARKS.md#mixed-expert-precision-on-real-weights). The standard Pi worker uses the original Kitani hybrid. The profiler is a separate executable. Only the profiler can replace individual layers and request logits for every position. It needs exclusive access to the model's working memory on a 24 GiB M5 Pro. Stop the serving worker at an idle boundary before profiling. Keep at least 135 GB of free scratch space for the files below, in addition to the local MLX models, Kitani pack and Engram file.

## Rebuild the three uniform layouts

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

## Measure and allocate

[Three independent prefixes](prompts.py) give 178 positions. Each line contains 24 to 128 token IDs. The [profiler](profile.hpp) resets state between prefixes, uses the Q4 reference for all other layers and measures mean KL divergence over all 248,320 vocabulary logits. It also counts winner changes. It reruns the first prefix before and after the sweep and requires exact teacher logits. Check the exit code before using the JSON.

```sh
python3 -B tools/precision/prompts.py > "$work/prompts.ids"
build/profile_moe "$work/kitani-q4.q4m5" models/qwen4_a3b_4bit_v2.engram \
  "$work/q2.q4m5" "$work/q3.q4m5" "$work/prompts.ids" > "$work/sensitivity.json"
python3 -B tools/rco_alloc.py --sensitivity-json "$work/sensitivity.json" \
  --budget-gib 15.2 --output "$work/map.json"
```

For an offline replay, use [the recorded scores](../../docs/reference/precision-sensitivity.json) as the allocator input. The published sweep used `94bfd76` before grouped Q2 prefill. Different arithmetic can change scores. Use [the frozen assignment](../../docs/reference/precision-map.json) to repeat the same weight comparison. The allocator reserves 1,850 MiB for dense weights and headroom. The trial used no extra active-bandwidth cap. The estimate excludes other serving allocations like cache, draft and working buffers. Per-expert DPA maps are research outputs and the packer rejects them.

## Pack and evaluate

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
