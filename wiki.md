# Qwen4 A3B on M5 Pro

Technical review for December 11, 2026. The serving engine reviewed here is `69bf88e`. The benchmark record through `8429263` also includes the isolated QSA projection experiment. Measurements use the 24 GiB M5 Pro on macOS 26.6.2. [Benchmark record](docs/BENCHMARKS.md) · [Release checks](docs/RELEASE_CHECKS.md)

## Release assessment

The current native Pi profile has the highest documented pooled wall decode throughput on the 36-task fresh-coding suite. It produced **182.41 decode tok/s**, of which **144.75 tok/s** came from replies that passed their executable checks, counting time spent on all replies. The latest packed DeltaNet change preserved all 36 replies, the 31 passing results, and the nine passes on 12 held-out task families. A cold 23,559-token coding request passed at **149.34 decode tok/s** with both Neural Engine projections active. A verbatim code copy reached 578.77 decode tok/s on a separate workload that reused code from the prompt. [Packed DeltaNet results](docs/BENCHMARKS.md#packing-deltanet-verifier-matrix-operands) · [Prompt-copy qualification](docs/RELEASE_CHECKS.md#current-m5-pro-results)

At the current output mix, reaching 300 fresh-coding decode tok/s requires a **39.2% reduction in decode time**. The current release delivers 60.8% of that throughput target. The 31/36 pass rate and the default guard’s behavior under hard output caps remain part of the usability assessment. [Live quality comparison](docs/BENCHMARKS.md#integrated-server-validation)

## Serving stack and model choice

| Component | Current configuration |
|---|---|
| Pi endpoint | `http://127.0.0.1:8080/v1` with model ID `qwen4-35b-a3b-kitani-uncensored` |
| HTTP and streaming | `tools/serve_openai.py` formats requests, tokenizes prompts, streams worker output, handles cancellation and enforces the reasoning guard. One native worker serves generation. |
| Target and storage | `build/qwen4_m5` loads a native Q4M5 Kitani hybrid pack with Q3 routed experts, Q4 dense projections and the v2 NVMe-streamed Engram table. |
| Context | Q4 KV cache, 262,144 configured token capacity and 512-token prompt chunks. Capacity is a configuration limit. The latest cold coding qualification used 23,559 input tokens. |
| Draft and verifier | Coding-fitted Q4 DFlash2, up to seven draft proposals, confidence cutoff 0.45, projected draft vocabulary with the coding token prior, and consistent batched target verification. The target checks proposals against its full vocabulary. |
| Prompt copy | Greedy matching spans can use the native verifier at widths up to 128. New code falls through to DFlash2. |
| Default generation | Temperature 0, presence penalty 0, repetition penalty 1 and a 3,072-token reasoning budget. Request settings can override sampling. |

The localhost health check and process inspection during this review showed the Python listener on port 8080 and its child executing this repository’s `build/qwen4_m5`. The process check found no running llama.cpp server. The Python listener is the OpenAI-compatible adapter. Inference runs locally through the repository’s Metal 4 engine and Core ML projections. [Serving entry point](tools/serve_openai.py) · [Native CLI](src/main.cpp)

**Kitani** is the checkpoint publisher. The project’s packer starts from the verified hybrid MLX-derived base, applies 34 changed BF16 projections in the engine’s Q4_G64 format, and reuses the tokenizer and v2 Engram. This gives the requested fine-tune a supported native runtime. In the recorded 12-task comparison with the original hybrid target, Kitani passed 11 tasks and delivered 124.2 passing tok/s, versus 10 tasks and 122.0 passing tok/s. That comparison covers those tasks and settings. [Kitani packing](README.md#kitani-qwen4-35b-a3b-uncensored) · [Native target comparison](docs/BENCHMARKS.md#direct-block-prediction-from-target-activations)

**ISTA-DASLab GSQ-RCO** was downloaded and measured in a separate llama.cpp experiment. Its mixed IQ expert formats, BF16 Engram metadata and DeltaNet coefficient parameterization require native loader and kernel work. An independent IQ3_S decoder matched the reference samples, and the study found that conversion to the existing affine formats would change weight values. The native Kitani server stayed on the supported Q4M5 path. In the archived HTTP test, two-token MTP gave GSQ 83.8 coding tok/s and 54.5 prose tok/s. Native Kitani gave 98.9 and 66.7 on those requests, with different context settings. Those rates include prompt processing. [GSQ-RCO archive](docs/GSQ_RCO.md)

## What the engine accelerates

| Path | Implementation and evidence |
|---|---|
| Prefill | Chunkwise WY DeltaNet, tiled QSA and indexer attention, and grouped MoE execute on Metal. Large prompt chunks submit groups of four transformer layers while keeping the token tile size. [Prefill benchmark](README.md#1-prefill-chunkwise-wy-parallel-deltanet--81-gqampp32-qsa--m5-mpp-densemoe---prefill-chunk-512) |
| QSA verification | The native path shares Q4 key and value loads across neighboring query rows, handles pairs crossing split boundaries, and specializes dense attention for the native head shape. The dense specialization reduced isolated attention and merge time by 17.64% across 126 bit-identical fixtures. The paired coding result moved from 177.62 to 178.07 tok/s. [Attention measurements](docs/BENCHMARKS.md#specializing-dense-q4-attention-for-the-native-head-shape) |
| Routed experts | GPU routing and shared weight reads amortize Q3 expert work across verifier rows. In an earlier instrumented eight-row target pass, gate/up and down together took 11.69 ms against a 28.76 ms median target cycle, about 41%. [Stage timings](docs/BENCHMARKS.md#time-by-native-verifier-stage) |
| Vocabulary verification | Packed FP32 activations give adjacent SIMD lanes contiguous reads for the full-vocabulary Q4 projection. All 87 recorded rows preserved the winning ID and nonfinite status. [Vocabulary benchmark](docs/BENCHMARKS.md#packing-full-vocabulary-verifier-activations) |
| DeltaNet verification | Packed matrix inputs and Q4-weight operands preserve the operation order through convolution and rollback. The resident copy uses 407.11 MiB and is gated by the estimated combined target and draft Metal working set. All 21 isolated fixtures matched bit for bit. Median projection and convolution time fell by 5.84%. [DeltaNet benchmark](docs/BENCHMARKS.md#packing-deltanet-verifier-matrix-operands) |
| Dedicated Neural Engine | Two checkpoint-bound Core ML packages run target layer-1 Engram key/value projection and the DFlash2 context projection. Metal owns the remaining target and draft blocks, RoPE, cache updates and verification. The cold release check recorded 23,552 Engram rows and 2,840 draft-context rows on the Neural Engine. [Neural Engine placement and checks](docs/BENCHMARKS.md#dedicated-neural-engine-during-generation) |

The Metal matrix accelerators and the dedicated Neural Engine are distinct hardware. The Core ML path checks package binding and selected compute devices. In a recorded eight-row draft FFN test, Core ML took 690 µs including transfers, versus 613 µs through Metal submission and completion. The scaled five-layer Neural Engine draft prototype took 3.58 ms against 2.37 ms for the native Metal draft on captured positions and retained numerical differences. Broader Neural Engine execution remains experimental. [FFN and five-layer trials](docs/BENCHMARKS.md#a-contiguous-five-layer-draft-on-the-neural-engine)

## Benchmark history

Each row compares the two arms from its own 36-task run. The control varies as changes land, so percentage changes come from comparisons within each row. Pooled wall decode divides total generated tokens by total decode seconds and excludes load and prefill. Passing throughput applies the same denominator and counts tokens only from passing responses. [Benchmark methodology](docs/BENCHMARKS.md#single-session-coding-throughput)

| Native fresh-coding comparison | Control → candidate decode tok/s | Executable checks | Reply parity |
|---|---:|---:|---|
| Consistent verifier and projected draft screen | 163.97 → 170.11 | 25/36 → 31/36 | Profile change. Passing throughput rose from 96.18 to 135.00 tok/s. |
| Confidence cutoff 0.40 → 0.45 | 176.65 → 177.88 | 31/36 → 31/36 | 36/36 identical |
| Shared Q4 cache reads through 256 tokens | 177.86 → 177.81 | 31/36 → 31/36 | 36/36 identical |
| Q4 query pairs across split boundaries | 177.73 → 177.92 | 31/36 → 31/36 | 36/36 identical |
| Specialized dense Q4 attention | 177.62 → 178.07 | 31/36 → 31/36 | 36/36 identical |
| Packed full-vocabulary verifier projection | 177.68 → 180.84 | 31/36 → 31/36 | 36/36 identical |
| Packed DeltaNet verifier operands | **180.50 → 182.41** | **31/36 → 31/36** | **36/36 identical** |

The latest paired run measured 180.34 tok/s on the 12 held-out tasks, up from 178.01, and passing throughput improved from 143.25 to 144.75 tok/s. The paired wall-throughput change was +1.05%, with a task-bootstrap 95% interval of +0.56% to +1.50%. The earlier six-case cold coding suite passed all six cases at a pooled 144.75 tok/s. The latest 149.34 tok/s cold result is one repeated fixture from that suite. [Exact comparisons](docs/BENCHMARKS.md#packing-deltanet-verifier-matrix-operands) · [Cold-suite breakdown](docs/BENCHMARKS.md#integrated-server-validation)

An older hybrid A3B profile measured 127.1–132.3 wall decode tok/s on a coding refactor and 171.2 on structured math. NanoAttention’s archived RTX PRO 6000 results were 370.1 output tok/s at one concurrent request and 6,950 aggregate tok/s at 640 concurrent requests. Those measurements use different hardware, workloads or formats. The directly comparable speed claim for this release comes from the local paired coding suite. [Older native results](README.md#historical-m5-pro-summary-b1095d6-131072-configured-capacity-q4_0-kv) · [NanoAttention comparison](docs/GSQ_RCO.md#nanoattention-comparison)

## Correctness and operational review

| Check | Evidence and remaining scope |
|---|---|
| Host checks | This review reran public header checks, bounds, reasoning guard, draft shortlist, packer output and Python tests. Python reported 38 passes with two NumPy-dependent skips. The hosted build for `8429263` succeeded. [GitHub build](https://github.com/mhudecheck/qwen4_a3b_mac/actions/runs/48883088112) |
| Native Metal | Archived logs from this release report 97/97 passes each on seeds 0 and 1. The release record still contains a seed-2 penalized top-k ID mismatch at row 2, rank 45. The review used the release logs for these GPU results. [Release gates](docs/RELEASE_CHECKS.md#current-m5-pro-results) |
| Verifier semantics | The default CLI verifier uses the canonical single-token target for greedy parity. Pi enables batched verification for speed. `--consistent-verify` aligns arithmetic across supported widths, and the paired checks establish parity between the specific release arms. Near-tie selections can still vary across verifier paths. [Parity investigation](docs/RELEASE_CHECKS.md#two-token-parity-finding-and-correction) |
| Metal prefill failure | The reported timeout coincided with a second full-size worker on the 24 GiB machine. The serving fix splits long prefill submissions and retries once with a smaller chunk on a fresh worker before the first response token. A failure after streaming begins is reported to the client. Later runs completed at 20,558 and 23,559 input tokens. A 17,974-token record lookup completed but returned the adjacent value. [Timeout investigation](docs/BENCHMARKS.md#metal-prefill-timeout-recovery) |
| Repetitive reasoning | The reported loop triggered the guard after 248 tokens in tokenizer replay. Live recovery returned the expected integer, JSON array and executable SQL statement. A structured tool call was truncated at 128 output tokens and passed at 192. Strict-format coverage has one remaining regex failure from a separate retry-instruction fixture. [Guard and retry results](docs/BENCHMARKS.md#reply-format-after-a-reasoning-retry) |
| Deployment | The packed DeltaNet worker passed the cold request and streaming check after a request-boundary restart. This review checked the live endpoint and process without restarting it. [Cold restart result](docs/BENCHMARKS.md#packing-deltanet-verifier-matrix-operands) |

## Remaining work

1. **Reduce target cost and improve accepted tokens per cycle together.** The instrumented stage profile makes routed experts the largest measured target block at eight rows. Packing another expert input layout increased isolated gate/up time by 2.20%, including the transpose. An earlier held-out replay capped out at an estimated 262.0 tok/s even with perfect proposals at the available widths and the costs used in that replay. Wider drafts, branch verification and learned suffix predictors need fresh trajectory benchmarks with executable checks before they can justify a release. [Stage profile](docs/BENCHMARKS.md#time-by-native-verifier-stage) · [DeltaNet and expert packing](docs/BENCHMARKS.md#packing-deltanet-verifier-matrix-operands) · [Held-out replay](docs/BENCHMARKS.md#direct-block-prediction-from-target-activations)
2. **Qualify the packed QSA projection end to end.** The isolated two-output-channel prototype reduced median GPU time by 22.00% including the transpose and matched all four projection outputs bit for bit in 21 fixtures. At eight rows the median moved from 147.50 to 109.13 µs. The prototype has no live paired result and is outside the serving build. The four-output variant regressed sharply at eight rows. [QSA projection trial](docs/BENCHMARKS.md#packing-qsa-projection-activations)
3. **Measure Neural Engine work on the full critical path.** Keep coverage for package binding, device placement, fallback and checkpoint numerical parity. Future groups of operations need to offset Core ML submission, conversion and transfer costs while retaining held-out completion quality. [Neural Engine trials](docs/BENCHMARKS.md#dedicated-neural-engine-during-generation)
4. **Improve release reproducibility and ownership boundaries.** The tracked coding runner provides a small executable suite. The latest 36-task comparison has published result tables and local run artifacts. Versioned workload definitions and a tracked paired runner would make that larger comparison directly reproducible from a clean checkout. Hosted CI covers the arm64 build and host checks. Native Metal and checkpoint-backed release checks remain local. Continue extracting verification, benchmark and reference code from `src/engine.mm` in small moves that preserve fixture names, operation order and rollback assertions. [Coding runner](tools/bench_coding.py) · [CI workflow](.github/workflows/build.yml) · [Refactor plan](docs/IMPLEMENTATION_PLAN.md)

## Checking the release locally

Use the existing Pi provider and the model ID shown above. The commands below check service readiness, build and verify the native engine, and show the tracked coding benchmark options. Schedule heavyweight checkpoint comparisons separately from interactive Pi use on the 24 GiB machine. [Pi setup](README.md#kitani-qwen4-35b-a3b-uncensored) · [Manual release gates](docs/RELEASE_CHECKS.md#manual-m5-gates)

```sh
curl -fsS http://127.0.0.1:8080/health
pi --provider local-qwen4 --model qwen4-35b-a3b-kitani-uncensored
make -j4 check-headers test
./build/qwen4_m5 verify --seed 1
python3 tools/bench_coding.py --help
```
