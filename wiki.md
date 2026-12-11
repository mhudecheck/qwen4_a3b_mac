# Qwen4 A3B on M5 Pro

Technical review for December 11, 2026. Pi runs the native worker at `17758c6` on a 24 GiB M5 Pro with macOS 26.6.2. This release parallelizes the hyperconnection mixer and routed expert projections, and reads the Neural Engine’s draft output in place after partial acceptance. [Benchmark record](docs/BENCHMARKS.md) · [Release checks](docs/RELEASE_CHECKS.md)

## Release assessment

The deployed worker delivered **180.12 decode tok/s** and **142.94 passing tok/s** on 36 fresh coding tasks. It passed 31, including nine of the 12 held-out tasks. All replies matched the earlier **182.41 tok/s** DeltaNet run, which remains the highest recorded rate on this suite. The parallel mixer improved wall throughput by 1.70% in its paired comparison. The routed expert kernel added 0.99% in two further paired rounds. [Mixer comparison](docs/BENCHMARKS.md#parallel-hyperconnection-mixing) · [Expert comparison](docs/BENCHMARKS.md#parallel-q3-expert-activation-and-scatter) · [Per-task timings and reply hashes](docs/reference/experts-17758c6.csv)

| Same 8,415 generated tokens | Earlier DeltaNet peak | Deployed worker |
|---|---:|---:|
| Wall decode time | 46.13 s | 46.72 s |
| Measured GPU time | 43.56 s | 42.95 s |
| Wall time outside measured GPU work | 2.58 s | 3.77 s |
| GPU decode tok/s | 193.20 | 195.92 |
| Held-out wall decode tok/s | 180.34 | 179.17 |

The current run took 0.58 seconds longer than the earlier peak, with 1.19 extra seconds outside measured GPU work. That interval includes CPU execution and waiting. Comparing separate sessions cannot isolate the effect of scheduling or memory pressure. The paired comparisons alternate request order and keep weights, prompts and output settings fixed. [Earlier run](docs/BENCHMARKS.md#packing-deltanet-verifier-matrix-operands)

**300 tok/s remains open.** This workload would need to finish decoding in 28.05 seconds. The latest run spent 42.95 seconds on the GPU, so eliminating all other time would still leave a 14.90-second gap.

In the selector-cache trace at `ef61979`, the target alone used 38.95 seconds across 1,973 verifier cycles. At that target cost, free drafting and rollback would still require at least 5.92 output tokens per cycle, up from 4.27. The 425 fully accepted eight-row cycles in that trace averaged 270.1 tok/s, 2.95 ms per cycle over budget. [Cost by verifier width](docs/BENCHMARKS.md#cost-of-fully-accepted-verifier-cycles)

The earlier 578.77 tok/s result verified code already in the prompt. [Prompt copy](docs/BENCHMARKS.md#verifying-code-copied-from-the-prompt)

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
| QSA verification | The native path shares Q4 key and value loads across neighboring queries and split boundaries, specializes dense attention for the native head shape, and projects pairs of QSA channels from transposed FP32 inputs. All 21 projection fixtures matched bit for bit. The packed projection cut median isolated GPU time by 22.99% and raised paired coding throughput by 1.08%. [Attention measurements](docs/BENCHMARKS.md#packing-qsa-projection-activations) |
| Hyperconnection mixer | Each lane handles one row after the dot products finish. The complete mixer ran faster on 83/84 verifier fixtures, with a 7.71% median time reduction. [Mixer benchmark](docs/BENCHMARKS.md#parallel-hyperconnection-mixing) |
| Routed experts | For two to six verifier rows, participating tokens share the activation and scatter work across lanes. GPU routing and shared weight reads amortize Q3 expert work across verifier rows. In an earlier instrumented eight-row target pass, gate/up and down together took 11.69 ms against a 28.76 ms median target cycle, about 41%. [Stage timings](docs/BENCHMARKS.md#time-by-native-verifier-stage) |
| Vocabulary verification | Packed FP32 activations give adjacent SIMD lanes contiguous reads for the full-vocabulary Q4 projection. All 87 recorded rows preserved the winning ID and nonfinite status. [Vocabulary benchmark](docs/BENCHMARKS.md#packing-full-vocabulary-verifier-activations) |
| DeltaNet verification | Packed matrix inputs and Q4-weight operands preserve the operation order through convolution and rollback. The resident copy uses 407.11 MiB and is gated by the estimated combined target and draft Metal working set. All 21 isolated fixtures matched bit for bit. Median projection and convolution time fell by 5.84%. [DeltaNet benchmark](docs/BENCHMARKS.md#packing-deltanet-verifier-matrix-operands) |
| Draft selection | Two CPU caches hold exact FP16 codebook rows in about 10.08 MiB. They served 87.95% of predecessor lookups and 94.08% of successor lookups. Candidate selection time fell from 1.272 to 0.774 seconds over the full suite. [Selector measurements](docs/BENCHMARKS.md#caching-dflash2-selector-rows) |
| Dedicated Neural Engine | Core ML projects target layer-1 Engram keys and values and draft context from five target taps. The host now converts groups of eight adjacent tile positions. At 32 rows, the complete draft-context call fell from 699.21 to 523.79 µs and Engram from 594.50 to 536.83 µs. During verification the Neural Engine projects context while Metal finishes the target. After a rejection, Metal reads each committed K/V prefix at its original stride. [Prefix handling](docs/BENCHMARKS.md#reading-committed-neural-engine-rows-in-place) [Transfer benchmark](docs/BENCHMARKS.md#tiled-neural-engine-transfers) |

The Metal matrix accelerators and the dedicated Neural Engine are distinct hardware. The Core ML path checks package binding and selected compute devices. In a recorded eight-row draft FFN test, Core ML took 690 µs including transfers, versus 613 µs through Metal submission and completion. The scaled five-layer Neural Engine draft prototype took 3.58 ms against 2.37 ms for the native Metal draft on captured positions and retained numerical differences. Broader Neural Engine execution remains experimental. [FFN and five-layer trials](docs/BENCHMARKS.md#a-contiguous-five-layer-draft-on-the-neural-engine)

## Benchmark history

Each row compares two arms on the same 36 tasks. The last comparison pools two rounds with the order reversed. The control varies as changes land, so percentage changes come from comparisons within each row. Pooled wall decode divides total generated tokens by total decode seconds and excludes load and prefill. Passing throughput applies the same denominator and counts tokens only from passing responses. [Benchmark methodology](docs/BENCHMARKS.md#single-session-coding-throughput)

| Native fresh-coding comparison | Control → candidate decode tok/s | Executable checks | Reply parity |
|---|---:|---:|---|
| Consistent verifier and projected draft screen | 163.97 → 170.11 | 25/36 → 31/36 | Profile change. Passing throughput rose from 96.18 to 135.00 tok/s. |
| Confidence cutoff 0.40 → 0.45 | 176.65 → 177.88 | 31/36 → 31/36 | 36/36 identical |
| Shared Q4 cache reads through 256 tokens | 177.86 → 177.81 | 31/36 → 31/36 | 36/36 identical |
| Q4 query pairs across split boundaries | 177.73 → 177.92 | 31/36 → 31/36 | 36/36 identical |
| Specialized dense Q4 attention | 177.62 → 178.07 | 31/36 → 31/36 | 36/36 identical |
| Packed full-vocabulary verifier projection | 177.68 → 180.84 | 31/36 → 31/36 | 36/36 identical |
| Packed DeltaNet verifier operands | 180.50 → 182.41 | 31/36 → 31/36 | 36/36 identical |
| Packed QSA verifier projection | 177.86 → 179.78 | 31/36 → 31/36 | 36/36 identical |
| DFlash2 selector row cache | 176.68 → 179.05 | 31/36 → 31/36 | 36/36 identical |
| Parallel hyperconnection mixer | 172.21 → 175.15 | 31/36 → 31/36 | 36/36 identical |
| Parallel Q3 gate/up at widths 2–6 | 172.83 → 174.54 | 31/36 → 31/36 each round | 72/72 identical |

The packed QSA comparison covered the same 1,973 verifier cycles per arm. The 95% task-bootstrap interval for the wall throughput change was +0.02% to +2.00%. A second optimization of the shared attention output projection cut isolated GPU time by 13.84% but lost 0.36% on pooled live wall throughput across two rounds. The release kept the original output projection. [QSA comparison](docs/BENCHMARKS.md#packing-qsa-projection-activations) · [Attention output trial](docs/BENCHMARKS.md#specializing-the-attention-output-projection)

An older hybrid A3B profile measured 127.1–132.3 wall decode tok/s on a coding refactor and 171.2 on structured math. NanoAttention’s archived RTX PRO 6000 results were 370.1 output tok/s at one concurrent request and 6,950 aggregate tok/s at 640 concurrent requests. Those measurements use different hardware, workloads or formats. The directly comparable speed claim for this release comes from the local paired coding suite. [Older native results](README.md#historical-m5-pro-summary-b1095d6-131072-configured-capacity-q4_0-kv) · [NanoAttention comparison](docs/GSQ_RCO.md#nanoattention-comparison)

## Output quality

The production run used temperature zero, reasoning disabled and a 768-token output cap. Each task requested one fenced implementation or query. Passing throughput counts generated tokens from successful replies over the time spent decoding all replies, including failed attempts. This measures usable output under the suite's checks. It does not measure the time to complete an interactive Pi session.

| Language | Executable checks | Generated tokens | Wall decode tok/s | Passing tok/s |
|---|---:|---:|---:|---:|
| Python | 11/12 | 3,624 | 167.52 | 134.75 |
| JavaScript | 12/12 | 3,029 | 199.04 | 199.04 |
| SQLite | 8/12 | 1,762 | 178.57 | 74.39 |
| **Total** | **31/36** | **8,415** | **180.12** | **142.94** |

All five failed replies reached a normal stop. Three contained two code blocks. Testing those blocks separately helped distinguish format problems from incorrect implementations. The original scores stand.

| Failed task | Observed failure |
|---|---|
| `exact_steps` | Both Python blocks passed independently. Returning two blocks violated the single-implementation requirement. |
| `first_or_change` | The query treated a previous NULL state as the first event, so it emitted repeated NULL states. |
| `required_skills` | The first query mishandled extra skills and empty requirements. The second query passed independently. |
| `exact_tags` | Both alternatives referenced a missing `item_id` column. The supplied schema uses `id`. |
| `expand_bands` | The derived table defined `k` while the query referenced `n`. It also bounded output values to 0–39 instead of applying offsets to each lower bound. |

All three held-out failures were SQLite tasks. The highest-value quality check is a fresh set of SQL schemas with NULLs, empty sets and nonzero lower bounds. A retry should be judged on its final executable result and the time spent on both attempts. Selecting whichever block passes a hidden fixture would overstate production quality.

## Correctness and operational review

| Check | Evidence and remaining scope |
|---|---|
| Host checks | Public header checks, bounds, reasoning guard, draft shortlist and packer output passed. Python 3.12 with NumPy passed 40/40 tests. The default interpreter passed 38 with two NumPy-dependent skips. [Hosted build history](https://github.com/mhudecheck/qwen4_a3b_mac/actions/workflows/build.yml) |
| Native Metal | The deployed build passed 99/99 checks on seeds 0, 1 and 3, including partial tiles, routed expert slot parity and draft K/V ring wrap. Seed 2 passed 98/99. IDs 376 and 3428 swapped positions 45 and 46 in a top-64 fixture. That pair is below Pi's default top-20 cutoff. Both checkpoint-specific Neural Engine tests passed, including every partial draft tile and the Engram multi-tile case. [Exact scores](docs/RELEASE_CHECKS.md#seed-2-penalized-top-k) |
| Verifier semantics | The default CLI verifier uses the canonical single-token target for greedy parity. Pi enables batched verification for speed. `--consistent-verify` aligns arithmetic across supported widths, and the paired checks establish parity between the specific release arms. Near-tie selections can still vary across verifier paths. [Parity investigation](docs/RELEASE_CHECKS.md#two-token-parity-finding-and-correction) |
| Metal prefill failure | The reported timeout coincided with a second full-size worker on the 24 GiB machine. The serving fix splits long prefill submissions and retries once with a smaller chunk on a fresh worker before the first response token. A failure after streaming begins is reported to the client. Later runs completed at 20,558 and 23,559 input tokens. A 17,974-token record lookup completed but returned the adjacent value. [Timeout investigation](docs/BENCHMARKS.md#metal-prefill-timeout-recovery) |
| Repetitive reasoning | The reported loop triggered the guard after 248 tokens in tokenizer replay. Live recovery returned the expected integer, JSON array and executable SQL statement. A structured tool call was truncated at 128 output tokens and passed at 192. Strict-format coverage has one remaining regex failure from a separate retry-instruction fixture. [Guard and retry results](docs/BENCHMARKS.md#reply-format-after-a-reasoning-retry) |
| Deployment | After the request-boundary restart, the cold 23,559-token request returned the same 637-token passing implementation at 147.21 decode tok/s. The Neural Engine processed 23,552 Engram and 2,840 draft-context rows. Pi streaming passed. [Cold restart result](docs/BENCHMARKS.md#parallel-q3-expert-activation-and-scatter) |

## Code review

| Area | Finding | What to preserve or change |
|---|---|---|
| Worker lifecycle | [The adapter](tools/serve_openai.py) serializes generation, drains cancellation and reaps an incomplete worker before another request can use its pipes. A prefill timeout lowers the adapter's chunk setting for subsequent requests too. | Keep the one-worker limit on this machine. After recovery, check the active chunk size before comparing prefill rates. Cover cancellation while queued and after the first streamed token in [serving tests](tests/test_serving.py). |
| Speculative state | [The native engine](src/engine.mm) reuses scratch buffers across projection stages. Partial acceptance must restore the DeltaNet state, QSA ring and Engram history at the same committed position. | Keep raw projection comparisons and rollback tests together. A test of only the final winning token can miss corruption that affects the next request. |
| Neural Engine boundary | [Package validation](src/ane_model.hpp) checks compute-plan placement and weight digests. Row counters show submitted work. Neither is a measurement of hardware utilization. | Keep the checkpoint-specific [context](tests/ane_draft_context.cpp) and [Engram](tests/ane_ple.cpp) tests. Compare total latency including copies before extending offload. |
| Test ownership | The 12,216-line `src/engine.mm` combines dispatch, state management, fixtures and CPU reference checks. The 36-task run publishes audited timing data, while its workload and executable checker are still local. | Extract fixture generation first. Track the larger suite and its execution environment so another M5 owner can reproduce the published comparison. |

## Remaining work

1. **Reduce target cost and improve accepted tokens per cycle together.** The instrumented stage profile makes routed experts the largest measured target block at eight rows. Packing another expert input layout increased isolated gate/up time by 2.20%, including the transpose. An earlier held-out replay capped out at an estimated 262.0 tok/s even with perfect proposals at the available widths and the costs used in that replay. Wider drafts, branch verification and learned suffix predictors need fresh trajectory benchmarks with executable checks before they can justify a release. [Stage profile](docs/BENCHMARKS.md#time-by-native-verifier-stage) · [DeltaNet and expert packing](docs/BENCHMARKS.md#packing-deltanet-verifier-matrix-operands) · [Held-out replay](docs/BENCHMARKS.md#direct-block-prediction-from-target-activations)
2. **Reduce time outside GPU execution.** In separate 36-task runs the difference between wall and GPU decode time ranged from 2.58 to 5.52 seconds. A scheduling override produced nearly identical held-out rates. Caching exact selector rows cut candidate selection time by 39.16% and raised paired throughput by 1.34%, with a 95% task-bootstrap interval of +0.43% to +2.35%. Next, separate submission delays from time waiting for completion and measure variation over multiple paired rounds. [Host timing](docs/BENCHMARKS.md#tiled-neural-engine-transfers) · [Cache comparison](docs/BENCHMARKS.md#caching-dflash2-selector-rows)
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
