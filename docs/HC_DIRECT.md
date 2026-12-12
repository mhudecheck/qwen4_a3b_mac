# Direct hyperconnection output for attention

Set `QWEN4_HC_DIRECT=1` before starting the native process to try the verifier path. The switch is read once when recording the first eligible batch. It defaults off. The experiment starts from `399ac47` and requires no model changes.

## What changes

Each attention mixer normally writes a row-major FP32 matrix, then a packing kernel reads it back for the next projection. The new HC up epilogue writes those two adjacent output channels straight into DeltaNet's eight-row matrix fragments or QSA's transposed input. DeltaNet repeats the last live token for padding. The same FP32 pair also goes to the DFlash2 tap when requested.

With packed DeltaNet weights, matrix verification and packed QSA enabled, this removes 40 pack dispatches and their barriers plus up to five tap dispatches per forward pass. At eight rows it avoids 5 MiB of intermediate FP32 stores and reads, plus 320 KiB of tap reads. Those are logical accesses. Cache hits affect the actual DRAM traffic. The projection weights, per-stream normalization, dot products and reduction order are unchanged.

The existing attention scratch is reused after the HC down barrier. Its first 64 KiB can hold eight rows of attention input. Inverse norms start at 256 KiB. Unpacked attention, MLP mixers, final hidden states, single-token decode and prefill retain their original layouts.

## Reproduce

```sh
make -j3 all build/hc_direct check-headers
./build/hc_direct --verify 0
for seed in 0 1 2 3
do
    ./build/hc_direct --bench "$seed"
    ./build/hc_direct --stream "$seed"
done
```

The [standalone fixture](../tests/hc_direct.mm) loads synthetic Q4_G64 weights. At every width from two to eight it compares packed attention input bytes against both production pack kernels, checks all five tap positions against the original mixed rows, and checks low-rank values, injection gates, next-square resets and guard regions. One tap case reuses the packed scratch as the destination. The remaining cases check independent output buffers.

The [raw results](reference/hc-direct.csv) report median GPU microseconds per call. Both variants include normalization, down, up and production of the packed attention input. Timings exclude tap capture and the subsequent attention projection. Three warmup batches precede 15 measured batches of 32 calls per arm with alternating order. Warm trials reuse one weight pair. Streaming trials rotate across 32 up/down allocations totaling 72 MiB. Both use the production scratch alias. Tests ran on an M5 Pro on December 11, 2026.

## Direct epilogue measurements

All 112 matched trials were faster. The median paired reduction across 56 warm cases was 6.98%, and across 56 streaming cases it was 7.34%. Here are the medians across seeds for the streaming cases, in microseconds.

| Rows | DeltaNet control | DeltaNet direct | QSA control | QSA direct |
|---:|---:|---:|---:|---:|
| 2 | 24.18 | 21.64 | 23.88 | 21.52 |
| 3 | 26.35 | 23.90 | 25.99 | 23.80 |
| 4 | 29.58 | 27.02 | 29.23 | 26.98 |
| 5 | 35.07 | 32.44 | 34.87 | 32.42 |
| 6 | 32.95 | 31.45 | 32.67 | 31.50 |
| 7 | 38.74 | 36.90 | 38.41 | 37.01 |
| 8 | 46.10 | 43.51 | 45.89 | 43.76 |

Seeds 0–3 passed the bitwise checks. The fixture cannot establish whole-model greedy parity, coding accuracy or wall throughput. Those require a matched native run on the same checkpoint and prompts.
