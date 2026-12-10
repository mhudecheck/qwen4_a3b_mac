# Measuring prefill and decode on M5

The README matrix is historical. `--max-context 131072` reserves capacity; it does not mean 131,072 tokens were supplied. The recorded prefill prompts were 1,024, 4,096 and 7,712 tokens. The actual starting length is not recorded for every decode row. Their original token lists, repetitions, cache state and thermal measurements are not available here. Do not infer sustained speed at a full window or compare those figures to other engines without matching workloads.

## Repeatable reference workload

From the repository root, build and pack the three checkpoints as described in the README. Run `bash tools/benchmark_tokens.sh /tmp/qwen-run-01` (use a fresh output directory). This runs native CLI inference, not HTTP or tokenization. It saves exact commands, input and output IDs, machine/toolchain details and raw timings, then fails on mismatched IDs. Run without other GPU jobs, on the same power profile; record thermal conditions before each series (`pmset -g therm` where available). Do not include the warm-up in the range. The script starts a new process per run; neither OS file cache nor GPU frequency is forced cold. It also checks a second serve request that restores a 256-token prefix and prefills one new token.

The prompt is token `846` repeated 256 times, context capacity 512, prefill chunk 32, Q4 KV, 24 requested outputs, EOS ignored. Prefill yields the first token; the CLI times **23** subsequent decoded outputs. Compare `none` against `dflash2` (K=3, shortlist 32,768). This intentionally repetitive case is a reproducibility check, **not** a proxy for coding or prose throughput. Use separate prompt files for those claims. To reproduce a partial-rejection stress case replace `--tokens` in a saved command with `248045,846`; see the parity correction in [release checks](RELEASE_CHECKS.md).

### Example measured rows (default greedy-equivalent verification)

Apple M5 Pro, macOS 26.6.2, Apple clang 21, build SDK 26.5 (`/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk`; `xcrun --show-sdk-version` alone reported 27.0), one unreported warm-up followed by three runs per mode. Range is min–max, not a confidence interval. Prefill GPU TPS is `256000 / gpu_ms`; wall TPS includes host work. Load time is separate. Thermal state was not recorded.

| Mode | Actual prompt / capacity | Prefill wall tok/s | Prefill GPU tok/s | Decode wall tok/s | Decode GPU tok/s |
|---|---|---:|---:|---:|---:|
| none | 256 / 512 | 390.82–391.24 | 573.5–575.1 | 89.52–94.77 | 93.03–97.68 |
| DFlash2 | 256 / 512 | 273.78–383.83 | 566.5–569.4 | 88.88–94.56 | 92.10–97.38 |

The older README speculative figures used a batched target. Add `--parallel-verify` to opt into that execution strategy; it can produce different IDs. Do not use it for the exact-parity gate.

Exact packed artifacts (SHA-256; upstream download revisions were not recorded):

```
7223d3b845f6a3a99a34ad974498e32e6fa6c3418f5f73a7504d51ef5eba0bba  qwen4_a3b_hybrid_q3e.q4m5
9016cc988cb8e2ddf93c70f79e7a1cd65cbdbfcbb8ad18d6a5ebf282a7f0a048  qwen4_a3b_4bit_v2.engram
c868f341af32203ee2b1216978bc48b09ba0d7f58fd0890373462c68f5573781  qwen4_a3b_dflash2_q4.q4m5
```

For new results publish the repository commit, packed hashes, prompt file, actual cached prefix and new input lengths, accepted/drafted counts, all measured runs and skipped cases. Report cold-start or server latency separately. `make bench` is a synthetic microbenchmark, not a substitute for these checkpoint runs. The opt-in `ane-probe` diagnostic detects private framework classes; it does not execute or measure work on the ANE.
