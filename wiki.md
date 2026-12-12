# Qwen4 A3B on M5 Pro

Technical review for December 11, 2026. Tested on a 24 GiB M5 Pro with macOS 26.6.2. [Benchmark record](docs/BENCHMARKS.md) · [Release checks](docs/RELEASE_CHECKS.md) · [Target vocabulary](#target-projection-and-verifier-scheduling) · [Host command reuse](#reusing-verifier-commands-across-fresh-prompts)

## Release assessment

**Pi runs the full-vocabulary worker at `6d6f2b4`.** It uses the original Kitani Q3 experts, matched DFlash2 draft, Metal 4 target and Neural Engine projections. All 36 answers matched the earlier release, with **31/36 passing and 9/12 held out**. The standalone production test delivered **173.06 wall tok/s**. The updated kernels with [reused commands](#reusing-verifier-commands-across-fresh-prompts) reached **187.01** in a separate instrumented session. The earlier 182.41 peak sits between those two measurements. The difference comes mostly from GPU time, which ranged from 42.48 to 45.85 s on the same outputs. In [a same-worker comparison](#same-worker-verifier-kernel-comparison), the new kernels improved throughput **1.98%** on the same outputs. The separate command reuse test measured **+1.21%**.

| Standalone builds, 8,415 tokens | Wall s | GPU s | Wall tok/s | GPU tok/s | Passing tok/s | Held-out tok/s |
|---|---:|---:|---:|---:|---:|---:|
| [Previous production](docs/reference/release-c18dada.csv) | 47.15 | 43.96 | 178.47 | 191.41 | 141.63 | 174.90 |
| [Current full vocabulary](docs/reference/release-6d6f2b4.csv) | 48.62 | 45.85 | 173.06 | 183.55 | 137.34 | 165.64 |
| [Current optional screen](docs/reference/screen-6d6f2b4.csv) | 44.79 | 41.98 | 187.86 | 200.47 | 149.08 | 185.84 |

The **187.86 tok/s** result uses `--approx-target-screen`. Each row selects 8,192 tokens and rescores them using the original Q4 head. The measurements found no missed answers on the suite. A new prompt can still lose its full-vocabulary winner. The screen remains off in Pi. [The controlled experiment](#target-projection-and-verifier-scheduling) measured a 5.57% gain with identical output. The standalone timing difference in the table includes changes between sessions.

The live release reproduced the previous **637-token** interval-merging answer after a fresh **23,559-token** prompt. Prefill ran at 950.99 tok/s and decode at 140.68 tok/s. The Neural Engine projected 23,552 Engram and 2,840 draft-context rows. All three fixed-prompt Pi checks passed.

## Earlier release comparisons

The [release at `c18dada`](docs/reference/release-c18dada.csv) passed **31/36**, including **9/12 held out**, with all 36 answers identical to production. It delivered **178.47 wall tok/s**, 191.41 GPU tok/s and 141.63 passing tok/s. All three fixed prompts passed after deployment. Across two [paired comparisons](#december-11-paired-decode-trials), greedy scoring, caching and the narrow expert path together increased throughput **0.69%**. The [post-trial control](docs/reference/bf16-q3-control.csv) and [repeat](docs/reference/bf16-q3-repeat.csv) reproduced all answers at 157.91 and 164.16 wall tok/s. The earlier DeltaNet peak remains faster than these standalone release runs. The new results support a modest improvement within a session.

**Pi keeps the original Kitani weights.** [The 40-layer BF16 conversion and refit](#full-bf16-expert-conversion-and-draft-refit) scored 28/36 at 180.08 wall tok/s, below the release score. The opt-in [single-block stop](#throughput-review-and-next-experiments) passed **32/36** with the original prompts. The default stayed at **31/36**. Both passed **9/12** held out. Two instrumented runs reached **178.93 and 176.11 wall tok/s** with identical replies. [Host time and memory comparison](#accounting-for-time-outside-the-gpu) · [BF16 conversion](#direct-bf16-weights-and-a-protected-precision-floor) · [Q2 kernels and causal drafting](#paired-q2-and-causal-drafting)

The [restored worker at `36f0864`](docs/reference/precision-production.csv) ran at **145.75 wall tok/s**, **157.39 GPU tok/s** and **115.66 passing tok/s**. All 36 replies matched the release, with **31/36 passing and 9/12 held out**. The mixed and direct Q3/Q4 trials scored 24, 27 and 29 out of 36. The subsequent one-layer BF16 conversion scored 23. [Full review of the mixed precision work](#real-checkpoint-trials-and-release-decision) · [Same-weight speed comparison](#same-weight-speed-check)

The [regular worker at `8f0e319`](docs/reference/draft-distill-control.csv) reached **180.59 wall tok/s**, **194.76 GPU tok/s** and **143.31 passing tok/s**. The [earlier strict run](docs/reference/strict-fe673c3.csv) reached 175.64 wall tok/s with the same profile. That run matched all 36 previous replies and passed **31/36**, including **9/12** held out. SQLite accounts for four of the five failures. Metal runs the main model and draft. The Neural Engine handles Engram and draft-context projections.

The reference release at `17758c6` delivered **180.12 decode tok/s** and **142.94 passing tok/s** on 36 fresh coding tasks. It passed 31, including nine of the 12 held-out tasks. All replies matched the earlier **182.41 tok/s** DeltaNet run, the earlier peak before the December 11 paired trials. The parallel mixer improved wall throughput by 1.70% in its paired comparison. The routed expert kernel added 0.99% in two further paired rounds. [Mixer comparison](docs/BENCHMARKS.md#parallel-hyperconnection-mixing) · [Expert comparison](docs/BENCHMARKS.md#parallel-q3-expert-activation-and-scatter) · [Per-task timings and reply hashes](docs/reference/experts-17758c6.csv)

| Same 8,415 generated tokens | Earlier DeltaNet peak | Reference `17758c6` | Audit `9b6ad69` | Experts `717ed57` | Draft replay `aafb392`, first | Strict `fe673c3` | Regular draft `8f0e319` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wall decode time | 46.13 s | 46.72 s | 47.78 s | 46.99 s | 49.90 s | 47.91 s | 46.60 s |
| Measured GPU time | 43.56 s | 42.95 s | 43.86 s | 43.56 s | 46.78 s | 44.05 s | 43.21 s |
| Wall time outside measured GPU work | 2.58 s | 3.77 s | 3.92 s | 3.43 s | 3.12 s | 3.86 s | 3.39 s |
| GPU decode tok/s | 193.20 | 195.92 | 191.85 | 193.18 | 179.88 | 191.03 | 194.76 |
| Held-out wall decode tok/s | 180.34 | 179.17 | 174.44 | 175.27 | 167.09 | 174.35 | 178.70 |

**DeltaNet led this earlier comparison.** The `8f0e319` run was 1.00% below that peak. GPU execution was about 0.35 seconds shorter, but time outside measured GPU execution grew by about 0.81 seconds. The experimental draft reached 180.95 tok/s and needed more verification work than the regular draft. These are separate sessions. The timing variation between the two `aafb392` runs was larger than the gap to the peak. The [paired comparison](docs/BENCHMARKS.md#replaying-metal-commands-during-speculative-decoding) isolates the effect of draft command reuse, which improved wall throughput by 0.57%.

The reference run took 0.58 seconds longer than the earlier peak, with 1.19 extra seconds outside measured GPU work. That interval includes CPU execution and waiting. Comparing separate sessions cannot isolate the effect of scheduling or memory pressure. The paired comparisons alternate request order and keep weights, prompts and output settings fixed. [Earlier run](docs/BENCHMARKS.md#packing-deltanet-verifier-matrix-operands)

**300 tok/s remains open.** The same 8,415 tokens would need to finish decoding in 28.05 seconds, 20.57 seconds sooner than the latest full-vocabulary standalone run. GPU work alone exceeded that budget by 17.80 seconds. At the 37.77-second target cost in the warm diagnostic run, even free drafting, rollback and host work would yield only about 223 tok/s at the observed acceptance rate. Reducing host overhead alone cannot close the gap.

In the selector-cache trace at `ef61979`, the target alone used 38.95 seconds across 1,973 verifier cycles. At that target cost, free drafting and rollback would still require at least 5.92 output tokens per cycle, up from 4.27. The 425 fully accepted eight-row cycles in that trace averaged 270.1 tok/s, 2.95 ms per cycle over budget. [Cost by verifier width](docs/BENCHMARKS.md#cost-of-fully-accepted-verifier-cycles)

A second measure matters for coding. The reference suite spent 9.86 seconds generating 1,737 tokens in five failed answers. Even if those five answers had passed at the same length and speed, useful throughput would rise only to 180.12 tok/s. Getting 300 useful tokens per second at the current passing-token share would require about 378 raw tok/s. The stated decode target remains 300 raw tok/s.

The earlier 578.77 tok/s result verified code already in the prompt. It measures an editing workload where most text can be copied. [Prompt copy](docs/BENCHMARKS.md#verifying-code-copied-from-the-prompt)

## Target projection and verifier scheduling

The first paired run with an approximate target vocabulary reached **186.12 wall tok/s**. All 36 replies matched in hash, length, stop reason and verdict across the two arms, with 8,415 decoded tokens each. The difference was **+5.57%** with a 95% task bootstrap interval of **+4.51% to +6.61%**. The candidate was faster on 35 of 36 tasks. This clears the earlier standalone peak on these prompts. Full verification remains the default because a shortlist can omit the winning token on unfamiliar text.

| Original prompts, same checkpoint and draft | Passed | Held out | Wall s | GPU s | Wall tok/s | GPU tok/s | Passing tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Full vocabulary](docs/reference/target-head-full.csv) | 31/36 | 9/12 | 47.73 | 44.38 | 176.31 | 189.62 | 139.92 |
| [Screened vocabulary](docs/reference/target-head-screened.csv) | 31/36 | 9/12 | 45.21 | 42.02 | 186.12 | 200.26 | 147.71 |

**What changed.** Each verifier row can reuse the fitted DFlash2 vocabulary screen to score 248,320 projected tokens and then rescore 8,192 candidates using the original Q4 output weights. At eight rows the weight and catalog payload drops from 286.1 MB to at most 114.3 MB, including the basis, permutation and bias. These are requested data sizes. The benchmark did not collect DRAM counters. The draft and target reuse the same score buffer in turn. The model checkpoint is unchanged. [Method, checks and reproduction](docs/BENCHMARKS.md#screening-the-greedy-target-vocabulary)

**Where the gain stops.** Screening saved 2.52 s of wall time on the same answers. Producing 8,415 tokens at 300 tok/s requires 28.05 s. Even the screened run still needs to save 17.16 s. The original target and fitted draft remain matched. The earlier BF16 conversion fell below the quality gate, so no lower-precision expert is enabled.

**Attention and state.** [Parallel QSA](docs/reference/qsa-parallel.csv) schedules the existing normalization and rotary embedding math across rows, and stages cache updates before writing the four-slot ring. The median isolated time fell 49.74% over widths two to eight. [Direct mixer output](docs/HC_DIRECT.md) avoids up to 40 layout conversions and five separate draft tap writes per forward pass. Verifier command reuse keeps the same buffer addresses on eligible fresh prefills while resetting sequence state. These changes were absent from the paired vocabulary test above.

## Same-worker verifier kernel comparison

The [paired diagnostic build](https://github.com/mhudecheck/qwen4_a3b_mac/tree/perf/verifier-kernel-pair) alternated the previous and updated dispatches for every coding task. The trial used [direct HC output and coalesced norm reads](docs/HC_DIRECT.md) and [parallel QSA normalization, RoPE and cache updates](docs/reference/qsa-parallel.csv). Both arms kept full-vocabulary verification, the same resident weights, identical sampling settings and fresh prefill. Both recorded 2,055 verifier command segments with reuse disabled. This isolates the kernel schedule from the separate command reuse experiment.

| Same worker and 8,415 tokens | [Previous dispatches](docs/reference/kernels-control.csv) | [Updated dispatches](docs/reference/kernels-trial.csv) |
|---|---:|---:|
| Checks and held out | 31/36 and 9/12 | 31/36 and 9/12 |
| Decode seconds | 49.65 | 48.69 |
| Target GPU seconds | 41.383 | 40.535 |
| Draft GPU seconds | 4.633 | 4.689 |
| Commit GPU seconds | 0.390 | 0.390 |
| Outside measured GPU seconds | 3.246 | 3.071 |
| Wall tok/s | 169.48 | 172.84 |
| Passing tok/s | 134.50 | 137.16 |

**The updated schedule won 27/36 pairs.** Pooled throughput increased **1.98%** with a 95% paired task bootstrap interval of **+0.26% to +3.44%**. The target saved 847 ms over 1,973 cycles, or 429 µs per cycle. Selector time also moved by 153 ms with no selector code change. The wall result includes that variation. The 15.01% isolated mixer improvement applies to one component, and the 49.74% QSA improvement covers normalization and cache writes. Neither scales to the whole model. All 36 reply hashes, finish reasons, token counts and executable verdicts matched. Do not add percentages from the three different experiments.

The diagnostic command uses `QWEN4_PROFILE_PAIR_KERNELS=1` with `build/qwen4_host_timing` from `58adfa6`. The [capture tool](tools/coding_suite/README.md) takes `--paired-stat pair_trial` and `--candidate-out`. The released worker has no per-request kernel switch.

## Reusing verifier commands across fresh prompts

The full-vocabulary run used the [parallel attention schedule](docs/reference/qsa-parallel.csv) and [direct mixer output with packed normalization](docs/HC_DIRECT.md) in both arms. The only switch in this run was whether to retain verifier commands. The order alternated by task on one diagnostic worker. **All 36 replies matched the release in both arms.** Retaining commands improved pooled decode speed **1.21%**. The 95% task bootstrap interval was +0.02% to +2.40%. Nineteen tasks got faster.

| Original Q3 and full vocabulary | Cold commands | Reuse |
|---|---:|---:|
| [Control](docs/reference/verifier-cold.csv) and [trial](docs/reference/verifier-reuse.csv) | 31/36 | 31/36 |
| Held out | 9/12 | 9/12 |
| Fresh prompt tokens | 2,677 | 2,677 |
| Prefill time from reported rates | 7.08 s | 5.14 s |
| Recorded verifier command segments | 2,055 | 449 |
| Time obtaining command slots | 471.19 ms | 121.36 ms |
| Measured GPU time | 42.40 s | 42.48 s |
| Wall time outside GPU | 3.15 s | 2.52 s |
| Wall decode time | 45.54 s | 45.00 s |
| Wall tok/s | 184.77 | 187.01 |
| Passing tok/s | 146.63 | 148.41 |
| Largest Metal allocation reading at request end | 17,115.06 MiB | 17,119.39 MiB |

The verifier recorded no new segments on 18 of the 36 warm requests. Others encountered new widths, state banks or attention layouts. Both arms ran 1,973 cycles and accepted 6,477 of 8,187 proposed tokens. That is 79.11% when weighted by proposal count. A mean of task percentages gives each prompt equal weight. Reduced slot time accounts for about 350 ms of the 630 ms difference outside the GPU. Selector time fell by 91 ms without a selector change. Those timings do not isolate the cause of the entire session-to-session drift. Measuring allocations at request end also misses prefill peaks.

Reuse keeps GPU addresses stable, invalidates prefix and copy checkpoints, clears both recurrent banks and resets convolution, raw-key history, draft KV, pending projections and token counters. Attention cache entries beyond the valid length remain inaccessible. The draft plan is rebuilt. A parked sequence, sampled path, invalid state, explicit reset or insufficient Metal headroom takes the cold path. The budget reserves the configured prefill workspace and 32 MiB for rounding and command storage. The real-checkpoint test compared a different, shorter prompt against an explicit reset and matched logits, ANE row counts, selected tokens and acceptance after rollback and prefix replay.

At `a62b764`, the timing worker ran with `QWEN4_HC_DIRECT=1`, `QWEN4_HC_NORM=1` and `QWEN4_PROFILE_PAIR_PREFILL=1`. Production `6d6f2b4` emits packed inputs directly. It shares draft score scratch with the attention index because the stages run sequentially. At the configured 262,144-token capacity the shared buffer saves 2 MiB of verifier scratch against the 1.27 MiB of additional resident normalization factors. The loader counts the factors before admitting a checkpoint, and only packs them when the shared scratch covers their size. This concerns steady-state decode. Retaining commands through a new prefill can increase transient usage.

## Full BF16 expert conversion and draft refit

**Keep the original Q3 model for Pi.** The [full BF16-derived target with its refitted draft](docs/reference/bf16-q3-refit.csv) ran at **180.08 wall tok/s** with **28/36 passing and 7/12 held out**. The regular release passed 31/36 and 9/12. All 36 reply hashes changed. Two tests improved and five regressed. No answer hit the token limit. Only one failed reply contained more than two fence lines, so a single-block stop cannot account for most of the difference.

| Original prompts | Python | JavaScript | SQLite | Held out | Output tokens | Wall tok/s | Passing tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Updated engine, original Q3](docs/reference/release-c18dada.csv) | 11/12 | 12/12 | 8/12 | 9/12 | 8,415 | 178.47 | 141.63 |
| [All BF16-derived Q3 layers + refit](docs/reference/bf16-q3-refit.csv) | 9/12 | 12/12 | 7/12 | 7/12 | 6,836 | 180.08 | 140.70 |
| [Restored Q3](docs/reference/bf16-q3-control.csv) | 11/12 | 12/12 | 8/12 | 9/12 | 8,415 | 157.91 | 125.31 |
| [Restored Q3, repeat](docs/reference/bf16-q3-repeat.csv) | 11/12 | 12/12 | 8/12 | 9/12 | 8,415 | 164.16 | 130.27 |

On the original weights, measured GPU execution took 43.96 s before packing and 50.08 s and 48.14 s after restoration. The corresponding outside-GPU intervals were 3.19 s, 3.21 s and 3.12 s. In this comparison most of the drift came from GPU execution. A cause such as clock throttling or DRAM contention would require additional counters. [Full timings and changed verdicts](docs/BENCHMARKS.md#target-specific-draft-and-coding-evaluation)

The candidate emitted 18.8% fewer tokens. Its shorter decode time does not establish a kernel speedup. Both runs used 17,823,072,256 bytes of Metal allocations at load. The [verified refit](docs/reference/bf16-q3-refit.json) used 8,680 causal training rows. On 699 separate validation windows KL fell from 0.908 to 0.813 while mean emitted tokens fell from 3.422 to 3.376. This fit improved distribution matching while shortening accepted prefixes. It did not close the accuracy gap.

The new [packing workflow](tools/precision/README.md) converts all 40 routed layers directly from BF16 to the existing Q3_G64 format. It keeps the original dense and shared weights, directory, padding and runtime kernels. Both checkpoints are exactly 15,719,596,032 bytes. The regular Metal engine and the separately instrumented draft collector were byte-identical before and after adding the calibration tools. The full pack ran on [the integration branch](https://github.com/mhudecheck/qwen4_a3b_mac/commit/4b09a65). The [Q3-only implementation](https://github.com/mhudecheck/qwen4_a3b_mac/commit/07fd44c) is available on main.

The previous single-layer comparison used the old draft. This trial requires a [new fit tied to the entire target](tools/draft_distill/README.md#refit-before-benchmarking-a-changed-target). The full SHA-256 matters because the language head stays unchanged. The collection, fit and live benchmark checks also bind the tape manifest, selected epoch, packed draft and screen. The fitting and validation prompts are distinct from the 36 coding tasks.

The collector observed 3,684,160 routed assignments in a single pass through 64 training prefixes. For the 468 of 10,240 layer-expert combinations with no observations, the fitter used the corresponding pooled layer statistics. It weighted each channel by its squared input activations, without cross-channel Hessian terms. [Independent samples across all 80 tensors](docs/reference/bf16-q3-reconstruction.csv) showed 33.38% less weighted gate/up error and 47.36% less weighted down error. All 80 improved on this calibration measure. [Tensor digests](docs/reference/bf16-q3-manifest.csv) · [Method and timing](docs/BENCHMARKS.md#direct-bf16-conversion-of-all-routed-experts)

**Expert traffic.** [Matching row pairs by expert overlap](docs/BENCHMARKS.md#adaptive-q3-expert-pairing) reduced logical expert visits by 7.25% across 60 recorded route plans. Only one case ran faster. The median GPU cost grew 2.57% including planning. Physical DRAM traffic was not measured. The release keeps adjacent pairs. The Q2 gate/up and paired down kernels stay on the experimental branch pending a BF16-derived Q2 model that preserves at least 31 coding passes.

## December 11 paired decode trials

Each comparison used one native Metal worker with the same Kitani weights and DFlash2 screen. Every task ran twice with a fresh prefill, the same seed and the original prompt. Order alternated control first, then candidate first on the next task. Timing covers decode only. The [tables and method](docs/BENCHMARKS.md#paired-decode-trials) include all 36 tasks per arm. Tiny differences between sessions remain hard to interpret.

| Same 8,415 tokens | Wall tok/s | Target GPU s | Selection s | Outside GPU s |
|---|---:|---:|---:|---:|
| [Control](docs/reference/exact-control.csv) | 177.64 | 39.724 | 0.422 | 2.880 |
| [New selector and expert path](docs/reference/exact-trial.csv) | 179.31 | 39.526 | 0.272 | 2.649 |
| [Reverse order, control](docs/reference/reverse-control.csv) | 179.72 | 39.070 | 0.651 | 3.050 |
| [Reverse order, new path](docs/reference/reverse-trial.csv) | 180.51 | 38.987 | 0.453 | 2.923 |

Each run took 1,973 verifier cycles and accepted 6,477 of 8,187 proposals. Both rounds reduced selector and target time. Pooling the measurements by task gives 178.67 → 179.91 wall tok/s. The 95% task bootstrap interval spans +0.33% to +1.11%. The reverse round alone includes zero. Each comparison has the same answers and acceptance decisions, so none of this gain comes from less output or a better draft. The standalone release omits phase instrumentation and the comparison worker's second codebook cache.

**Rollback queueing.** The verifier tail decides both acceptance and the next anchor. A correct draft cannot use that anchor before the tail finishes. [The experiment](https://github.com/mhudecheck/qwen4_a3b_mac/commit/0d023e4) queues the next greedy draft behind a partial rollback before the CPU waits. It uses only committed context rows. The engine waits for both submissions before returning and invalidates cached draft output on restore or a mismatched anchor, position, width or shortlist. A real-weight regression exercised rejection, restore, shorter budgets, width changes and reset.

All 780 queued drafts were reused. Both arms matched every production reply and passed 31/36 including 9/12 held out. Decode time fell by 138.50 ms while GPU time grew by 15.42 ms. The 0.30% wall-rate increase was inconclusive across tasks, so the change stays experimental.

**Expert gate and up projections.** The native verifier can exclude paths for six to eight rows when its width is at most five. The narrower kernel matched every byte on 84 recorded plans and 24 synthetic fixtures. All 48 eligible recorded cases improved in an interleaved GPU test. Median paired reductions at widths two through five were 4.95%, 4.58%, 4.31% and 3.94%. The original path still handles wider batches. Unrolling only the two-row expert case had little effect on the full mix.

**Draft scoring.** The new greedy loop stops scoring once cumulative confidence excludes a row. Sampling still evaluates every row to preserve random draws. A four-way cache holds the same number of codebook rows with 80 KiB more metadata. On 3,574 recorded windows the cut skipped 9,811 of 24,963 rows. Combined mapped row reads fell from 30,374 to 24,697, with all 92,759 comparisons matching across confidence boundaries. A warm CPU replay took 2.39 instead of 3.40 µs per window. These figures measure row accesses and CPU time. They provide no page-fault count.

**Hyperconnection mixing.** [The matrix experiment](https://github.com/mhudecheck/qwen4_a3b_mac/commit/ee638e1) uses a 512-thread down projection at widths six to eight. Four synthetic trials measured the complete mixer with injection at 28.10 → 26.19, 34.00 → 27.03 and 35.86 → 27.53 µs, respectively. The maximum observed absolute difference was 1.2 × 10⁻⁷. The [full run](docs/reference/hc-matrix.csv) changed 31 replies and dropped to 29/36 at 177.31 wall tok/s. Two previously failing tasks passed and four previously passing tasks failed. The release keeps its original summation order.

## Throughput review and next experiments

**The one-block response option improved the coding result to 32/36.** The original profile still scores 31/36. Both pass nine of 12 held-out tasks. The new option is explicit because Pi also handles explanations and multi-file edits. It is live on the local adapter and works with both streaming and ordinary JSON. The regular Metal executable rebuilt at `6140a2c` matches the prior production binary byte for byte. [Client options and timing instructions](tools/coding_suite/README.md#single-block-experiments)

| Output policy or weight change | Python | JS | SQLite | Total | Held out | Length caps |
|---|---:|---:|---:|---:|---:|---:|
| [Regular answer](docs/reference/host-timing-a.csv) | 11 | 12 | 8 | 31 | 9 | 0 |
| [Extra system instruction](docs/reference/code-only-prompt.csv) | 8 | 10 | 6 | 24 | 8 | 0 |
| [Stop after one complete block](docs/reference/fence-stop.csv) | 12 | 12 | 8 | 32 | 9 | 0 |
| [Layer 0 from BF16](docs/reference/precision-bf16-layer0.csv) | 7 | 10 | 6 | 23 | 8 | 4 |

The system instruction asked for just the solution. Replies shortened to 5,662 decoded tokens but lost nine previous passes and recovered only two. With `"stop_after_code_block": true`, the adapter instead recognizes the complete closing line of a triple-backtick fence, sends it to the client and cancels further generation. The tests cover a split delimiter, CRLF, backticks inside code, cancellation, raw history and the default behavior. The original user prompts, seeds, tool settings and [answer checker](tools/coding_suite/validate.py) stayed fixed.

The stop changed six replies. It rescued `exact_steps` and lost no passes. Both `required_skills` and `exact_tags` originally had four fence lines and still failed with two. The other remaining failures were `first_or_change` and `expand_bands`. The server reported 7,454 completion tokens versus 8,415, down 11.42%. The stop trial took 56.75 seconds of client time including prefill and transport. Some cancellations have no completed native timing record, so the trial has no comparable decode tok/s figure. Keep this result separate from the unmodified benchmark.

### What limits decode

At 300 tok/s, the 8,415-token run has 28.05 seconds. The [first instrumented run](docs/reference/host-timing-a.csv) and [repeat](docs/reference/host-timing-b.csv) spent 39.03 and 39.42 seconds executing the target on the GPU. Even a free draft and zero CPU overhead would leave a ceiling of about 216 tok/s at the earlier target cost. At the first run's 19.78 ms per target cycle, 5.5 output tokens per cycle would yield about 278 tok/s before paying for any draft, rollback or host work. Both throughput levers matter.

The control's 4.44 tokens/cycle and 79.4% acceptance can be reproduced by weighting individual task rates by output length. That gives longer answers more influence. The new worker counts 8,415 tokens over 1,973 cycles, or **4.27 per cycle**, and 6,477 accepted proposals out of 8,187, or **79.11%**. Accepted tokens plus cycles can exceed the timed output count when a batch crosses EOS. The corresponding pooled tokens per cycle for direct, grouped and mixed weights were 3.86, 3.88 and 3.84.

Small improvements are worth keeping when paired runs reproduce them. They do not add up to the 300 tok/s target. The historical peak and subsequent sessions were measured separately. A gap in measured GPU and wall time cannot by itself establish a thermal cause, codebook page faults, cache hit rates, GPU occupancy or register spills. The fast-math and single-read trials already failed on measured correctness or latency, independently of those hypotheses.

### Accounting for time outside the GPU

The [diagnostic worker](src/host_timing.hpp) records submission and feedback times on a common host clock. It counts overlapping submissions once and reports timing totals after each request. [The auditor](tools/coding_suite/host_profile.py) verifies complete cycle coverage and reconciles the phases against the worker's wall and GPU rates. Both sessions produced the same 36 replies. Values below are seconds across the suite.

| Phase | First | Repeat | Interpretation |
|---|---:|---:|---|
| Draft setup | 0.177 | 0.184 | Input preparation before the first commit |
| Draft submission to feedback less GPU | 0.321 | 0.341 | Includes scheduling and callback latency |
| Draft resume | 0.015 | 0.017 | After the feedback callback |
| Candidate selection | 0.862 | 0.583 | Includes readback, validation and confidence cuts |
| Target setup | 0.865 | 0.843 | Includes 0.483 and 0.473 seconds obtaining reusable command slots |
| Target submission to feedback less GPU | 0.861 | 1.445 | Largest increase, +0.584 seconds |
| Target resume | 0.029 | 0.022 | Includes any exposed Neural Engine work |
| Acceptance, rollback and state updates outside GPU | 0.180 | 0.193 | Setup, waits and resume combined |
| **Total outside GPU** | **3.309** | **3.628** | Totals use unrounded components |
| **Wall decode tok/s** | **178.93** | **176.11** | All 8,415 tokens reproduced |

Neural Engine calls took 1.478 and 1.460 seconds in aggregate. Only 10.73 ms and 0.00 ms extended past final verifier feedback. The target queue interval grew by more than the total increase because candidate selection fell by 0.280 seconds. This accounting locates the variation in these runs. The old 2.58-second session lacked these counters, so it cannot identify what caused the historical gap.

The [reserve](docs/reference/delta-reserve.csv) and [off](docs/reference/delta-off.csv) trials used the same unpacked DeltaNet kernels. The first populated the packed layout and held it resident without using it. The second skipped the allocation. Metal allocation fell from 17,823,072,256 to 17,396,187,136 bytes, exactly 407.11 MiB. Time outside GPU execution fell from 3.286 to 2.961 seconds. Of that 0.325-second difference, 0.228 seconds came from selection. GPU execution rose from 44.01 to 44.24 seconds, leaving 177.94 versus 178.29 wall tok/s. Both runs reproduced all 36 replies. The selector changed more between two regular runs than between these memory settings. One sequential comparison cannot establish a memory effect, so production keeps the packed path.

### Direct BF16 weights and a protected precision floor

[The BF16 conversion](https://github.com/mhudecheck/qwen4_a3b_mac/blob/2af6f8e6fb4521742ba7e85f08336e1db4516805/tools/precision/README.md#direct-activation-weighted-bf16-conversion) used both original Kitani expert tensors for layer 0. The 1,610,613,008-byte extraction from revision `850b985a8b6cdad6f2637dcffaa2f8d1dd6e8ce9` had SHA-256 `a4a47a23ced18ace112a8dcbec67ebb90eaf4b4e8c46a381c19c2dad232e91fe`. The native collector accumulated squared input activations across 64 training prefixes, 11,513 positions and 92,104 expert selections. Two experts had no usable measurements and used the layer aggregate. The optimizer used diagonal second moments and coordinate descent, without full cross-feature Hessian terms. The original MLX3 groups were preserved on layers 1–39. The trial used no rotation.

All 971 metadata entries and every byte outside the two replacement tensors matched the original. An independent decoder checked every row against BF16. Gate/up mean row cosine increased from 0.97921 to 0.98228 and down cosine from 0.98080 to 0.98312. The training-weighted squared error fell 43.18% and 62.32% respectively. The 36-task score fell to 23, including eight held out. The run reached 176.58 wall tok/s but only 87.18 passing tok/s. Better weight reconstruction did not predict the resulting greedy answers. This is a one-layer trial. It cannot quantify a full BF16 conversion or establish that double quantization caused the earlier losses.

The old mixed map used Q2 at 20, 23 and 27–37. That last interval covers 11 consecutive layers. Of the five tap indices 20, 24, 28, 32 and 36, four coincide with Q2 layers. The engine captures each tap before attention, so the current layer's expert projection cannot alter its own incoming tap. Earlier changes can propagate to later taps. The initial 178-position calibration neither measured these interactions nor established a universally optimal layer order.

[The planner and BF16 packer](https://github.com/mhudecheck/qwen4_a3b_mac/blob/2af6f8e6fb4521742ba7e85f08336e1db4516805/tools/precision/policy.py) now default to at least Q3 and reject Q2 on layers 20–39. Earlier Q2 selections require the exact set of layers and joint verification evidence. This check validates a supplied report. It does not generate the evidence. The archived unconstrained mode is for reproduction. No new Q2 assignment qualified, and none of the new targets justified refitting the production draft.

### Paired Q2 and causal drafting

**Q2 gate/up follow-up.** The [interleaved verifier kernel](https://github.com/mhudecheck/qwen4_a3b_mac/commit/6c32d19) expands two-bit codes using FP16 mantissas, then applies the original FP32 scale and bias and retains the dot-product order. It matched the existing output byte for byte on [35 synthetic routing patterns](docs/reference/q2-gate-patterns.csv). Median time fell 22.32%. An [independent native sweep](docs/reference/q2-gate-down.csv) measured 179.91 → 139.52 µs for gate/up at eight rows with 36 distinct experts. Paired down took 66.20 µs. All 104 checks passed on each of four seeds. These timings justify a faster experimental kernel. They give no evidence that the Q2 checkpoint meets the 31/36 quality floor, so Pi keeps Q3.

[Paired Q2 down projection](https://github.com/mhudecheck/qwen4_a3b_mac/commit/1188e28) reuses the input sums and reads weights across two verifier rows. At width eight, the median GPU time fell from **145.76 to 66.51 µs** including input sums, versus 79.40 µs for paired Q3. It was faster at each tested width from two through eight. The [seven measurements](docs/reference/q2-paired.csv) used four experts shared per row pair, 36 unique experts at width eight, three warmups and nine interleaved batches of 16 iterations. Run `QWEN4_Q2_PAIR_BENCH=1 build/qwen4_m5 verify --seed 0` on the experimental branch. Gate/up, FWHT and the rest of the model are excluded. The paired path uses the same FP32 shared-weight correction as single-token decode. The old path rounded those shared weights to FP16. All four seeds passed 104/104 numerical checks. There is no demonstrated full-model Q2 speedup.

The [32-state causal selector](https://github.com/mhudecheck/qwen4_a3b_mac/blob/b2f64fe4a09389e1ff2aa4ec7c429df49d443866/tools/draft_distill/README.md#causal-selector-prototype) carries earlier token choices forward within each seven-token proposal. It trained on 8,514 causal examples from 64 prompts. On 705 separate validation windows the deployed selector accepted 1,954 of 2,629 proposed tokens. The recurrent selector accepted 1,945 of 2,648. It improved 27 prefixes and shortened 34. Mean emitted tokens fell from 3.7716 to 3.7589 and CPU replay rose from 3.49 to 9.82 µs/window. Native and NumPy replay agreed on all 4,932 choices and 705 widths per arm. This small recurrent head conditions selection on history while keeping the draft features and 16 candidates fixed. It cannot recover tokens missing from that set.

The [experimental branch](https://github.com/mhudecheck/qwen4_a3b_mac/tree/perf/sota-integration) retains the packer, calibration, Q2 and selector work. Production keeps its original weights, Q3 kernels and draft. The new diagnostic binary is separate from ordinary serving. The remaining speed work needs a cheaper target or a proposal model that improves accepted prefixes enough to pay for its own execution.

## Real checkpoint trials and release decision

**Keep the original Kitani hybrid.** None of the new packs improved coding accuracy. The best alternative preserved the held-out score but lost two passes overall. The two mixed runs lost four and seven passes. The [benchmark tables](docs/BENCHMARKS.md#mixed-expert-precision-on-real-weights) include every task's verdict, length, stop reason, digest and timings. [Build and calibration instructions](https://github.com/mhudecheck/qwen4_a3b_mac/blob/f177a31ae9873ba66ef4a7e094c2f8908a20a73b/tools/precision/README.md)

| Native M5 Pro run | Python | JavaScript | SQLite | All | Held out | Wall tok/s | Passing tok/s | Cycles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Regular Kitani, `94bfd76`](docs/reference/precision-control.csv) | 11 | 12 | 8 | 31/36 | 9/12 | 173.60 | 137.77 | 1,973 |
| [Mixed Q2/Q3/Q4 with FWHT](docs/reference/precision-mixed.csv) | 7 | 11 | 6 | 24/36 | 7/12 | 135.86 | 67.89 | 2,387 |
| [Q4 at layers 2–4, native Q3 elsewhere](docs/reference/precision-direct.csv) | 9 | 12 | 8 | 29/36 | 9/12 | 160.47 | 117.61 | 2,606 |
| [Same mixed pack with grouped Q2 prefill](docs/reference/precision-grouped.csv) | 9 | 11 | 7 | 27/36 | 7/12 | 138.86 | 81.55 | 2,379 |
| [Regular Kitani, `774b397`](docs/reference/precision-release.csv) | 11 | 12 | 8 | 31/36 | 9/12 | 144.96 | 115.04 | 1,973 |
| [Same worker, repeat](docs/reference/precision-repeat.csv) | 11 | 12 | 8 | 31/36 | 9/12 | 162.13 | 128.67 | 1,973 |
| [Previous engine, first](docs/reference/precision-prior1.csv) | 11 | 12 | 8 | 31/36 | 9/12 | 170.55 | 135.35 | 1,973 |
| [Previous engine, second](docs/reference/precision-prior2.csv) | 11 | 12 | 8 | 31/36 | 9/12 | 169.64 | 134.62 | 1,973 |
| [Experimental engine, last trial](docs/reference/precision-final.csv) | 11 | 12 | 8 | 31/36 | 9/12 | 151.43 | 120.17 | 1,973 |
| [Production, restored](docs/reference/precision-production.csv) | 11 | 12 | 8 | 31/36 | 9/12 | 145.75 | 115.66 | 1,973 |

Each language has 12 executable tasks. The held-out 12 are part of the 36. Reported wall decode includes drafting, verification and rollback. Passing tok/s counts tokens from successful answers over total decode time, including failures. The suite uses temperature zero, disabled thinking, no cached prompt tokens and a 768-token cap. It tests these coding tasks. It does not measure general-purpose model accuracy or long reasoning behavior.

The restored production worker passed all nine fixed-prompt Pi checks across three rounds. Its Python 3.12 suite passed 65/65 with NumPy. The default interpreter passed 57 and skipped eight. Local Metal verification passed 101/101 at each seed from 0 through 3.

### Integration and numerical review

On the [experimental branch](https://github.com/mhudecheck/qwen4_a3b_mac/tree/perf/sota-integration), the isolated `Kernel-sota` commit `12b33b7` was incorporated as `6fb57d9` on top of `823dcb9`. The integration preserved existing tests and build targets. Follow-up work at `94bfd76` added the native profiler, Kitani overlay, precision budget corrections, packer scoring improvements and numerical tests. `774b397` added grouped Q2 prefill and direct MLX3 selection. `f41bcc2` hardened the checkpoint reader and benchmark capture. The original scratch clone was left intact.

| Area | What changed | Evidence and limits |
|---|---|---|
| [Routed experts](https://github.com/mhudecheck/qwen4_a3b_mac/blob/f177a31ae9873ba66ef4a7e094c2f8908a20a73b/shaders/moe_kernels.metal) | Each layer selects Q2_G64, Q3_G64 or Q4_G128. Single-token decode, batched verification and prefill honor the format. Router bounds checks protect expert and slot lookups. | The [Metal comparisons](https://github.com/mhudecheck/qwen4_a3b_mac/blob/f177a31ae9873ba66ef4a7e094c2f8908a20a73b/src/verify/experts.mm) cover widths 1–8, grouped Q2 gate/up and down across tile boundaries, shared rows and padding. |
| [Down projection rotation](https://github.com/mhudecheck/qwen4_a3b_mac/blob/f177a31ae9873ba66ef4a7e094c2f8908a20a73b/src/fused_layers.hpp) | A normalized 512-point Walsh-Hadamard transform rotates the intermediate activations before consuming the rotated down weights. The shader uses one threadgroup barrier. | The CPU reference and Metal outputs agreed on the rotation fixtures. Weight quantization after rotation can still change the result. The regular Kitani file has no rotation flag. |
| [MLX packer](https://github.com/mhudecheck/qwen4_a3b_mac/blob/f177a31ae9873ba66ef4a7e094c2f8908a20a73b/tools/pack_mlx_qwen4.cpp) | Per-layer maps control clipped Q2/Q3 conversion, Q4 preservation and the optional rotation. Native MLX3 groups can be used for Q3 layers. The packer rejects unsupported per-expert maps. | Vectorized scoring matched scalar error on 3,072 groups. The synthetic Q2 weight MSE fell from 0.002551 to 0.001512. Synthetic Q3 squared error fell from 74.75 to 51.40. Real coding scores fell despite these results. |
| [Allocator](https://github.com/mhudecheck/qwen4_a3b_mac/blob/f177a31ae9873ba66ef4a7e094c2f8908a20a73b/tools/rco_alloc.py) | The planner checks actual layout sizes, supports memory and active-byte constraints, and uses discrete optimization to choose the final assignment. | Replaying the measured inputs reproduced the published map byte for byte. This trial used the memory budget only. The separate [Hessian-weighted Python quantizer](https://github.com/mhudecheck/qwen4_a3b_mac/blob/f177a31ae9873ba66ef4a7e094c2f8908a20a73b/tools/gsq_fwht_quant.py) remains an offline experiment. Neither candidate was packed directly from BF16. |
| [Adapter and runner](tools/coding_suite/bench.py) | XML tool parameters preserve CRLF-framed indentation and literal carriage returns in LF-framed values. The 32 MiB body limit remains in place. The runner rejects reported prompt reuse and records prefill, acceptance, Neural Engine and loop metrics. | Python 3.12 with NumPy passed 85/85. The default interpreter passed 69 and skipped 16. All 36 reference answers passed the validator, which rejected 36 constant, 12 incorrect and 36 incomplete answers. |

On the experimental branch all four verification seeds passed **104/104** locally. The Metal compile and recovery checks, headers, bounds, draft shortlist, reasoning guard, suffix lookup, clipping, FWHT and packer host checks passed. Hosted builds on that branch now compile the profiler and exercise the CPU contracts. Local testing remains necessary for numerical GPU checks and checkpoint-backed inference.

### Calibration and memory failure

The [profiler](https://github.com/mhudecheck/qwen4_a3b_mac/blob/f177a31ae9873ba66ef4a7e094c2f8908a20a73b/tools/precision/profile.hpp) compared a rotated Q4 reference with 80 individual substitutions across 40 layers. The [three prompts](https://github.com/mhudecheck/qwen4_a3b_mac/blob/f177a31ae9873ba66ef4a7e094c2f8908a20a73b/tools/precision/prompts.py) used Python, JavaScript and SQLite, with 64, 51 and 63 tokens respectively. Each position contributes the KL divergence of the Q4 distribution from the candidate over all 248,320 vocabulary entries. Only the selected layer's routed weights change. The first reference prompt reproduced identical logits before and after the whole sweep.

The first attempt failed with `MTL4CommandQueueErrorDomain` error 1. During this profiler run the GPU could not wire an additional layer while retaining the original weights. The revised profiler releases the old Metal buffer before binding the replacement and invalidates the fused plan. It finished all 40 layers without a second resident checkpoint. The serving build keeps its usual memory layout. This diagnosis applies to the instrumented failure. The earlier Pi prefill error carried the same code, which alone cannot establish the same cause.

The [scores](docs/reference/precision-sensitivity.json) and a 15.2 GiB budget yielded [21 Q4, six Q3 and 13 Q2 layers](docs/reference/precision-map.json). Q4 went to layers 0–19 and 22. Q2 went to 20, 23 and 27–37. Q3 went to 21, 24–26, 38 and 39. The estimated allocation including a conservative dense reserve was 16,309,551,104 bytes against 16,320,875,724 available under the planner's budget. This estimate excludes serving buffers. The sum of single-layer KL scores fell from 1.38259 for all converted Q3 to 0.33437. The calibration sample was small, the score ignored interactions and the production Q3 groups came directly from MLX3. These differences limit what the score can predict.

The [second assignment](docs/reference/precision-direct-map.json) used the three largest measured Q3 losses to select layers 2, 3 and 4 for Q4. It left the other 37 layers in native MLX3 and disabled rotation. This was a heuristic because the calibration tests used different weight sources and rotation. Changing six routed tensors added 216 MiB. All 971 tensor payloads of each candidate were compared byte for byte with the intended sources. Both retained all 891 non-routed tensors, including the same 34 fitted Kitani projections.

| Candidate | File bytes | SHA-256 |
|---|---:|---|
| Mixed with rotation | 15,996,420,096 | `8ede549e6a21c00b27e11f857a1e3e533f073992d46155c8da1ef5c8ff168d11` |
| Direct Q3/Q4 | 15,946,088,448 | `c2c28fb749e8f06250eedccdc604f87981c462d84830714e69d4fdffc00ab999` |

### What changed in the answers

* **Mixed with rotation** fixed `exact_steps` but lost eight previously passing tasks. Three replies exhausted the limit. Compared with the control, the score fell 19.44 percentage points. Only one complete reply matched.
* **Direct Q3/Q4** fixed `exact_steps`, `first_or_change`, `required_skills` and `exact_tags`. It lost `sum_slices`, `merge_streams`, `leaf_paths`, `previous_revision`, `price_drops` and `ancestor_depth`. Its 9/12 held out conceals a shift from four Python and one SQLite pass to three Python and two SQLite passes. It generated 10,050 timed tokens, up from 8,415. One reply hit the cap.
* **Grouped Q2 prefill** processed the same 2,677 input tokens at 328.18 tok/s, up from 286.51. New arithmetic changed 27 of 36 replies relative to the first mixed run. It recovered `balanced_indices`, `server_assignment` and `first_or_change`. The held-out total stayed at 7/12. Grouped Q2 applies to the experimental checkpoint. Pi's regular routed experts use Q3.

The control emitted 4.27 tokens per verification cycle. The three alternatives emitted 3.84, 3.86 and 3.88. Fewer tokens per cycle and longer answers increased total verifier work. This experiment changed several things together, so it cannot attribute the accuracy decline to Q2, rotation or requantization individually. A next calibration should score substitutions against the actual direct MLX3 baseline and reserve separate validation prompts for interactions before packing a full mixture.

### Generated suffix experiment

The [output-history index](https://github.com/mhudecheck/qwen4_a3b_mac/blob/f177a31ae9873ba66ef4a7e094c2f8908a20a73b/src/suffix_lookup.hpp) was evaluated offline against the 80 allowlisted draft-training prompts. For suffixes of at least four tokens and up to seven proposals, only 83 of 3,574 windows had a match. In those windows, the original draft had 347 accepted proposals. Replaying the matched continuation yielded 121 and produced zero correct proposals in 38 windows. For coding alone the corresponding counts were 78 of 2,096 windows and 336 versus 116 correct proposals. Requiring eight matched tokens left only 19 opportunities with 93 versus 54 correct proposals. These are fixed-history estimates. The output index stays off in Pi. Prompt lookup for copying text from the request stays enabled.

### Same-weight speed check

The initial 144.96 tok/s run prompted a second check. The same worker reached 162.13 tok/s on repeat. A clean rebuild of the prior engine at `823dcb9` matched the saved executable byte for byte. It reached 170.55 and 169.64 tok/s in two full runs. After switching back at an idle boundary, the updated engine reached 151.43 tok/s. Every one of these five runs emitted the same 8,415 tokens in 1,973 cycles with identical replies and verdicts. The first fixed-prompt Pi check on the experimental worker passed all three tasks. A later check missed the exact integer format once and passed on immediate retry.

Pooling the repeat and restored runs on either side of the two previous-engine runs gives 156.60 wall tok/s for the update and 170.09 for the previous build (-7.93%). The initial slow run is reported separately. Including it gives 152.52 wall tok/s across the three updated runs. The first two measurements on the same updated worker differed by 17.17 tok/s. Their GPU time fell from 54.76 to 48.50 seconds while time outside measured GPU work remained near 3.4 seconds. Power checks reported AC power and no recorded thermal warning. These sequential runs do not establish a cause for the variation or a production decode speedup. The earlier 182.41 tok/s run remains the fastest measured on this suite.

The two previous-engine runs both outpaced all three full runs of the grouped build on identical weights. Pi therefore returned to the production engine at `36f0864` with the original Kitani hybrid. Its executable matched the clean `823dcb9` build byte for byte. The production changes are limited to the adapter, tests and benchmark capture. The [experimental engine, packer and profiler](https://github.com/mhudecheck/qwen4_a3b_mac/tree/perf/sota-integration) remain available separately. The fresh production check reached 145.75 wall tok/s and 157.39 GPU tok/s, with 31/36 and 9/12 held out. All 36 replies, lengths, stop reasons and verdicts matched the previous release. Counting all three runs of each binary gives 161.12 wall tok/s for production and 152.52 for the grouped experiment. The same production executable ranged from 145.75 to 170.55 tok/s. That variation makes it hard to isolate the effect of the engine revision.

## Audit of the December 11 update

The updated engine and adapter at `e152353` keep the same model, 262,144-token capacity and seven-proposal limit. The changes affect HTTP requests, sampled verification and greedy draft selection. Unless otherwise labeled, the coding tables below are measurements of earlier builds.

| Area | Previous behavior | Change and evidence |
|---|---|---|
| Editing tools | The parser could remove indentation and spaces from the ends of string arguments. | Preserve string content after removing one template newline at each edge. Numeric and Boolean schema coercion still handles surrounding whitespace. |
| Stops and disconnects | The client could finish while the native worker continued to generate tokens. A clean socket close could go undetected. | Cancel at the first complete stop, including a match across token batches. Detect a clean FIN for non-streamed replies. A client that half-closes its write side can also trigger this check. |
| Request size | The adapter trusted the declared length. | Check the 32 MiB limit on fixed and chunked uploads. Reject conflicting framing, malformed sizes and oversized bodies. |
| Metal timeout | After recovery, later prompts inherited the smaller chunk size. | Set a retry-only ceiling on both fresh and cached prefill, including Engram lookahead. No retry once output has begun. The normal limit remains 512. |
| Metal grid size | Four kernels depended on exact host dispatch dimensions. | Check packed LM input, DeltaNet fragments, paired Q3 output and draft screen boundaries. Dispatch excess rows, columns and threadgroups and check untouched padding. Reject more than four picks per bucket. |
| Sampling penalties | At width eight, the CPU copied 1,986,560 mask bytes and allocated a map every cycle. | Store the eight row states in the bits of the existing 248,320-byte mask. Undo tentative counts when GPU work completes or throws. Six repeat windows match sequential history, including duplicates and evictions. This saves no mask work on greedy Pi requests. |
| Draft context | Committed raw taps were copied after the Neural Engine had already projected them. | Keep the verifier buffer until consumption. A mode switch or prefill continuation can still take ownership, and a checkpoint copies the correct prefix. This avoids 40–320 KiB of CPU copying per eligible cycle. |
| Candidate scores | The scalar routine accumulated the 256 terms for each candidate sequentially. | [NEON scoring](src/dflash_selector.hpp) runs candidates side by side while preserving FP32 operation order. The [isolated host test](docs/BENCHMARKS.md#vectorized-dflash2-candidate-scoring) measured 1.433 → 0.469 µs per group of 16. |
| Launch and reuse | Reproducing the coding setup required a long list of flags. Short, parked requests could allocate an unnecessary checkpoint. | `python3 -u tools/serve_openai.py --profile fast` selects the fitted draft, matching screen and both Neural Engine packages. The parser checks missing files and duplicate ANE thresholds. Short parked requests skip the extra save. |

The audit's throughput estimates depend on cost per cycle **and** tokens emitted per cycle. At 4.27 tokens per cycle, 300 tok/s requires 14.23 ms per cycle. Achieving 5.2 would raise the budget to 17.33 ms. Unique expert weight counts provide a lower bound on traffic. They cannot measure physical DRAM reads, cache hits or the time a different layout will save. The 67% top-16 coverage of rejected tokens is a proposal opportunity. It does not tell the selector which token to choose.

The release gate is a fresh, complete 36-task run with at least 31 executable passes. Compare held-out results, exact reply hashes, decoded length, GPU time, wall time and passing throughput. Keep the 36 prompts outside any new training set. A faster individual operation or an isolated long-context burst cannot establish 300 tok/s for the coding suite.

### Follow-up code review

| Finding | Implementation and limits |
|---|---|
| Shader math | [One Q4 decoder](shaders/q4_decode.h) handles both bias conventions. Target kernels pair centered nibbles with an adjusted bias. DFlash2 uses the original bias with unsigned nibbles. Blindly subtracting eight would alter draft logits. The [shared sigmoid](shaders/math_utils.h) bounds the exponential and preserves both established rounding orders. Metal tests cover all 16 nibble values, extreme inputs, infinities, zero and NaN. |
| Compilation | [The runtime](src/metal4_runtime.mm) bounds simultaneous compilation to four tasks, waits for all of them, checks exports in a fixed order and publishes pipelines together. A failed batch leaves the existing IDs intact. Median setup for 135 already-cached entry points fell from 25.78 to 11.81 ms. The [comparison](docs/BENCHMARKS.md#preparing-cached-metal-pipelines) excludes weight loading and decode. |
| Telemetry | [StepStats](include/qwen4/engine.hpp) travels with each decode result. Prefill sums Engram stalls across chunks. The CLI reads residency from the engine it is reporting. A later request on another engine can no longer replace these measurements. |
| Q3 dispatch | [The batched verifier](src/spec_verify.mm) reuses FP32 input sums across 2,048 outputs at widths two and four through eight. The single-row kernel stays faster at width three than computing sums for two pairs. The native gate/up path covers all interleaved widths two through eight. [Measured trade-offs](docs/BENCHMARKS.md#routing-and-input-reuse-at-717ed57) |
| Hyperconnections | At six or more rows the first kernel packs streams and computes inverse norms. The [up projection](shaders/common.metal) clears the next square buffer when injection is enabled. Attention still adds squares at widths two and three. The [verifier](src/spec_verify.mm) skips the attention reduction at four or more rows. In [three mixer trials](docs/BENCHMARKS.md#hyperconnection-stores-and-loop-unrolling), fully unrolling the Q4 word loop slowed both projections at every width from five to eight. Omitting unused stores saved 0.67% of mixer time at eight rows. Fusion still needs to preserve the reduction order and packed layout. |
| Pipelining | The last target logits determine the next anchor. Early Neural Engine projection overlaps the tail of the verifier. Submitting the next draft before that decision requires explicit prediction or a device-side handoff, plus a way to discard rejected work. |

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
| Routed experts | For two to eight verifier rows, participating tokens share the activation and scatter work across lanes. GPU routing and shared weight reads amortize Q3 expert work across verifier rows. In an earlier instrumented eight-row target pass, gate/up and down together took 11.69 ms against a 28.76 ms median target cycle, about 41%. [Stage timings](docs/BENCHMARKS.md#time-by-native-verifier-stage) |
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
| Paired down projection with shared input sums | 176.27 → 177.10 | 31/36 → 31/36 each round | 72/72 identical |
| Rollback replay, experimental | 172.31 → 171.90 | 31/36 → 31/36 each round | 72/72 identical |
| DFlash2 draft replay | 173.08 → 174.06 | 31/36 → 31/36 each round | 72/72 identical |

The packed QSA comparison covered the same 1,973 verifier cycles per arm. The 95% task-bootstrap interval for the wall throughput change was +0.02% to +2.00%. A second optimization of the shared attention output projection cut isolated GPU time by 13.84% but lost 0.36% on pooled live wall throughput across two rounds. The release kept the original output projection. [QSA comparison](docs/BENCHMARKS.md#packing-qsa-projection-activations) · [Attention output trial](docs/BENCHMARKS.md#specializing-the-attention-output-projection)

An older hybrid A3B profile measured 127.1–132.3 wall decode tok/s on a coding refactor and 171.2 on structured math. NanoAttention’s archived RTX PRO 6000 results were 370.1 output tok/s at one concurrent request and 6,950 aggregate tok/s at 640 concurrent requests. Those measurements use different hardware, workloads or formats. The directly comparable speed claim for this release comes from the local paired coding suite. [Older native results](README.md#historical-m5-pro-summary-b1095d6-131072-configured-capacity-q4_0-kv) · [NanoAttention comparison](docs/GSQ_RCO.md#nanoattention-comparison)

### Independent audit of the release tables

The [tracked runner](tools/coding_suite/README.md) recomputes every rate below from per-task measurements. Each release generated the same 8,415 tokens across 36 tasks. All 36 SHA-256 reply hashes, decoded lengths, finish reasons and verdicts matched across the eight tables. The local executable checker also reproduced all 36 verdicts from the saved replies for `17758c6`.

| Standard worker | Decode time | GPU time | Wall tok/s | Passing tok/s | Held-out tok/s |
|---|---:|---:|---:|---:|---:|
| [Selector cache](docs/reference/selector-ef61979.csv) | 48.38 s | 43.88 s | 173.94 | 138.03 | 174.55 |
| [Mixer and strided draft output](docs/reference/mixer-63d6486.csv) | 49.69 s | 44.17 s | 169.35 | 134.39 | 170.21 |
| [Parallel expert activation](docs/reference/experts-17758c6.csv) | 46.72 s | 42.95 s | 180.12 | 142.94 | 179.17 |
| [Audit release](docs/reference/audit-9b6ad69.csv) | 47.78 s | 43.86 s | 176.12 | 139.76 | 174.44 |
| [Input reuse and wide gate/up](docs/reference/experts-717ed57.csv) | 46.99 s | 43.56 s | 179.08 | 142.12 | 175.27 |
| [Draft replay](docs/reference/draft-aafb392.csv) | 49.90 s | 46.78 s | 168.63 | 133.82 | 167.09 |
| [Same build, repeat](docs/reference/draft-aafb392-repeat.csv) | 47.93 s | 44.59 s | 175.58 | 139.34 | 171.70 |
| [Strict math at `fe673c3`](docs/reference/strict-fe673c3.csv) | 47.91 s | 44.05 s | 175.64 | 139.38 | 174.35 |

The measurements vary more across sessions than many of the kernel gains. For example, the standard worker at `17758c6` ran 6.4% faster than the preceding release in separate sessions. The controlled comparison found a 0.99% gain for the kernel. Use the paired comparison to estimate the change attributable to the code. GPU time is reconstructed from rounded per-task rates.

## Output quality

The `9b6ad69` run used temperature zero, reasoning disabled and a 768-token output cap. Each task requested one fenced implementation or query. Passing throughput counts generated tokens from successful replies over the time spent decoding all replies, including failed attempts. This measures usable output under the suite's checks. It does not measure the time to complete an interactive Pi session.

| Language | Executable checks | Generated tokens | Wall decode tok/s | Passing tok/s |
|---|---:|---:|---:|---:|
| Python | 11/12 | 3,624 | 164.64 | 132.43 |
| JavaScript | 12/12 | 3,029 | 193.72 | 193.72 |
| SQLite | 8/12 | 1,762 | 173.90 | 72.44 |
| **Total** | **31/36** | **8,415** | **176.12** | **139.76** |

The 24 training-family prompts contributed 5,244 tokens and 22 passes. The 12 held-out prompts contributed 3,171 tokens and nine passes, yielding **122.35 passing tok/s**. These families were excluded from fitting the draft. Their repeated use to assess releases makes a fresh independent set important for judging generalization.

All five failed replies reached a normal stop. The checker accepts a single recognized code block or unfenced source. It ignores surrounding prose when there is a single block. Three contained two code blocks. Testing those blocks separately helped distinguish format problems from incorrect implementations. The original scores stand.

| Failed task | Observed failure |
|---|---|
| `exact_steps` | Both Python blocks passed independently. Returning two blocks violated the single-implementation requirement. |
| `first_or_change` | The query treated a previous NULL state as the first event, so it emitted repeated NULL states. |
| `required_skills` | The first query mishandled extra skills and empty requirements. The second query passed independently. |
| `exact_tags` | Both alternatives referenced a missing `item_id` column. The supplied schema uses `id`. |
| `expand_bands` | The derived table defined `k` while the query referenced `n`. It also bounded output values to 0–39 instead of applying offsets to each lower bound. |

The Python formatting failure alone cost 3.96 seconds. The four SQLite failures consumed 5.90 seconds, about 60% of SQLite decode time. In a separate Pi CLI check, an interval-expansion query initially failed. Giving Pi the actual SQLite diagnostic produced a passing repair. That extra attempt is outside the 36-task totals. A single repaired example does not establish a general benefit.

All three held-out failures were SQLite tasks. The highest-value quality check is a fresh set of SQL schemas with NULLs, empty sets and nonzero lower bounds. A retry should be judged on its final executable result and the time spent on both attempts. Selecting whichever block passes a hidden fixture would overstate production quality.

## Correctness and operational review

| Check | Evidence and remaining scope |
|---|---|
| Host checks | Public header checks, bounds, reasoning guard, draft shortlist and packer output passed. Python 3.12 with NumPy passed 54/54 tests, including 39 serving tests. [Hosted build history](https://github.com/mhudecheck/qwen4_a3b_mac/actions/workflows/build.yml) |
| Coding fixtures | All 36 reference answers passed. The checker rejected 36 constant answers, 36 truncated answers and 12 targeted mistakes. The 114 fixed and 288 seeded function cases check outputs and input preservation. SQLite runs 74 queries with empty and reordered data. [Fixtures and restrictions](tools/coding_suite/README.md#check-the-fixtures-on-macos) |
| Native Metal | Each of four seeds passed 104/104 on `774b397`. All four seeds passed 101/101 checks on `717ed57`, `aafb392` and `fe673c3`. The additional check compares gate/up output bytes and shared coefficients for every route count at widths two through eight. The old seed-2 rank reversal was in the serial FP32 reference. Accumulating the exactly representable fixture weights in double precision before rounding preserves the strict ID comparison. [Original scores and resolution](docs/RELEASE_CHECKS.md#seed-2-penalized-top-k) |
| Verifier semantics | The default CLI verifier uses the canonical single-token target for greedy parity. Pi enables batched verification for speed. `--consistent-verify` aligns arithmetic across supported widths, and the paired checks establish parity between the specific release arms. Near-tie selections can still vary across verifier paths. [Parity investigation](docs/RELEASE_CHECKS.md#two-token-parity-finding-and-correction) |
| Metal prefill failure | The reported timeout coincided with a second full-size worker on the 24 GiB machine. The serving fix splits long prefill submissions and retries once with a smaller chunk on a fresh worker before the first response token. A failure after streaming begins is reported to the client. After the update a new worker processed a 224,919-token prefill at 872.66 prompt tokens/s. This checks completion on one long input. It does not measure retrieval accuracy. Later runs completed at 20,558 and 23,559 input tokens. A 17,974-token record lookup completed but returned the adjacent value. [Timeout investigation](docs/BENCHMARKS.md#metal-prefill-timeout-recovery) |
| Repetitive reasoning | The reported loop triggered the guard after 248 tokens in tokenizer replay. Live recovery returned the expected integer, JSON array and executable SQL statement. A structured tool call was truncated at 128 output tokens and passed at 192. Strict-format coverage has one remaining regex failure from a separate retry-instruction fixture. [Guard and retry results](docs/BENCHMARKS.md#reply-format-after-a-reasoning-retry) |
| Latest Pi check | Pi reached the native worker. One directory produced commentary after `PI_READY`, while another returned only the requested text. The [strict test](tests/pi_smoke.py) with Pi’s default system prompt passed the literal and integer checks but missed compact JSON. With a fixed system prompt it passed all three. Earlier, a live stop returned only the requested prefix. Two sampled requests with the same seed and active penalties returned the same 12 integers. |
| Restored prefill | Capped and default schedules each reproduced their own fresh logits and sampled token exactly. Fresh widths 4 and 8 differed by up to 0.000402018 on synthetic weights. A smaller retry chunk can change near-tie decisions. |
| Earlier cold check at `17758c6` | After the request-boundary restart, the cold 23,559-token request returned the same 637-token passing implementation at 147.21 decode tok/s. The Neural Engine processed 23,552 Engram and 2,840 draft-context rows. Pi streaming passed. [Cold restart result](docs/BENCHMARKS.md#parallel-q3-expert-activation-and-scatter) |
| Cold check at `717ed57` | All 23,559 input tokens were new. Prefill reached 819.31 tok/s and the same passing 637-token answer decoded at 146.41 tok/s. The Neural Engine processed 23,552 Engram rows and 2,840 draft-context rows. |
| Cold check at `aafb392` | Prefill processed all 23,559 tokens at 970.69 tok/s. The same passing 637-token answer decoded at 139.79 tok/s. Both Neural Engine row counts matched `717ed57`. |

## Code review

| Area | Finding | What to preserve or change |
|---|---|---|
| Worker lifecycle | [The adapter](tools/serve_openai.py) serializes generation, drains cancellation and reaps an incomplete worker before another request can use its pipes. The smaller prefill ceiling expires after the retry. | Keep the one-worker limit on this machine. After recovery, check the active chunk size before comparing prefill rates. Cover cancellation while queued and after the first streamed token in [serving tests](tests/test_serving.py). |
| Speculative state | [The native engine](src/engine.mm) reuses scratch buffers across projection stages. Partial acceptance must restore the DeltaNet state, QSA ring and Engram history at the same committed position. | Keep raw projection comparisons and rollback tests together. A test of only the final winning token can miss corruption that affects the next request. |
| Neural Engine boundary | [Package validation](src/ane_model.hpp) checks compute-plan placement and weight digests. Row counters show submitted work. Neither is a measurement of hardware utilization. | Keep the checkpoint-specific [context](tests/ane_draft_context.cpp) and [Engram](tests/ane_ple.cpp) tests. Compare total latency including copies before extending offload. |
| Conversation state | [The worker](src/main.cpp) can preserve a long conversation while serving a short, unrelated request. [The engine](src/engine.mm) checks the available working set before allocating the temporary state. | Log the parked flag and newly processed prompt tokens in local performance work. A missed prefix can cost more than a complete short answer. [Context measurements](docs/BENCHMARKS.md#pi-conversation-replay) |
| Verification and release tooling | [Five GPU suites](src/verify/) now compile separately from request handling. The [coding suite](tools/coding_suite/README.md) tracks prompts, fixtures, runner and table auditor. | Keep the measured model and package identities with future performance tables. Recheck the released executable independently of instrumented comparisons. |

## Weight quality and deployment status

The audit attributed some coding failures to converting expert weights twice. The standard Kitani build takes its expert groups from the 3-bit MLX directory. Q4-to-Q3 conversion applies to a separate packer mode. The optional `--mse` search reduced error against the decoded Q4 source by **28.50%** across 61,440 groups. Two tied and the rest improved. It also supports Kitani’s 34 BF16 projections. The experiment has no demonstrated effect on the five coding failures. The [test table and sample selection](docs/BENCHMARKS.md#optional-clipping-during-packing) explain what was measured.

The listener now reserves its port before loading weights. This prevents a duplicate launch on the same address from consuming another model's working set. A second process using a different port or a standalone engine still needs separate scheduling. During the update the old worker drained at a request boundary. A temporary launch script failed, interrupting availability for about a minute. Restarting with the standard adapter restored service. The real Kitani checkpoint passed DFlash2 partial rejection, checkpoint replay, continuation from both borrowed and restored taps, and sequence reset. The new listener reported the original model, 512-token prompt chunk, Q4 KV and 262,144-token capacity.

## Engine structure and routed expert review

The [refactor at `6ac5b4e`](https://github.com/mhudecheck/qwen4_a3b_mac/commit/6ac5b4e) reduced [engine.mm](src/engine.mm) from 12,309 to 4,048 lines. The public engine API stayed unchanged. The main file still owns sequence state, prefill, decoding, cancellation boundaries and the order of speculative steps. Private headers share plan layouts and buffer contracts. Each implementation compiles independently.

| Area | Responsibility and review focus |
|---|---|
| [Q4M5 loader](src/q4m5_loader.mm) | Validates mapped directory entries and tensor extents, resolves formats and plans GPU-visible chunks. Metal views borrow the mapping, which must remain alive until the buffers are released. |
| [Target verifier](src/spec_verify.mm) | Records the two verifier batches and rollback. The logits buffer becomes scratch only after the router finishes reading it. The exact tests cover sparse masks and an extra dispatch row. |
| [DFlash2](src/dflash2.mm) and [MTP](src/mtp.mm) | Keep the parallel drafter and the single-layer predictor separate. Both rely on committed sequence positions. The live release used DFlash2. |
| [Sampling](src/engine_sampling.mm) and [GPU operators](src/engine_ops.mm) | Share sampling distributions, penalty history and dispatch helpers across the production paths and their tests. |
| [GPU checks](src/verify/engine_checks.hpp) | The operator, fused, speculative, expert and draft suites keep the original seed order. The split alone passed all 100 prior checks on seed one before the added coverage. |

The [two-round input reuse test](docs/BENCHMARKS.md#routing-and-input-reuse-at-717ed57) cut 0.45 seconds from 95.48 seconds of wall decode. Both rounds improved, but the 95% interval for the wall-rate change ran from −0.25% to +1.35%. The GPU interval was positive. All 72 pairs matched on text, token count, finish reason, check outcome and verifier decisions.

The [single-read prototype](docs/reference/q3-expert-routes.csv) cut logical expert visits at eight rows from 54.42 to 37.17. It took 92.11 µs, close to the prior 92.85 µs. Pairing rows and sharing input sums took 82.29 µs. The proposed four-row gate/up loader also preserved the outputs but increased latency. The [existing native path](docs/reference/q3-gate-wide.csv) won 59 of 72 repeated seven- and eight-row measurements. The shipped configuration combines that wider path with paired sums. The full release comparison includes both changes and the file split.

## Review of Metal command reuse

The target already reused commands. The draft still encoded five layers, the language head and candidate selection on every invocation. [DFlash2 now records those operations once per compatible batch shape](src/dflash2.mm). A request can accept just one row from an eight-row Neural Engine projection. The cache therefore keys on the memory stride and supplies the live prefix length separately. The [native comparison](src/verify/draft.mm) checks hidden vectors and top-16 outputs against fresh encoding and checks that a rejected row stays untouched. A sequence owns its command handles and releases them before its buffers go away.

| [Paired experiments against `717ed57`](docs/BENCHMARKS.md#replaying-metal-commands-during-speculative-decoding) | Reused steps | Stage time saved over two rounds | Wall throughput change and 95% interval | Decision |
|---|---:|---:|---|---|
| [DFlash2 draft](docs/reference/draft-replay.csv) | 3,104/3,942 | 219.93 ms | +0.57% (+0.12% to +0.97%) | Enable on the native worker |
| [Rollback](docs/reference/rollback-replay.csv) | 1,318/1,590 | 0.88 ms | −0.24% (−1.10% to +0.55%) | Keep on the [experiment branch](https://github.com/mhudecheck/qwen4_a3b_mac/tree/perf/rollback-replay) |

The cold recording cost matters. Reusing a rollback saved about 20 µs per warm step, but recording a new one added about 93 µs. Short coding requests barely broke even on that stage. Draft replay saved roughly 100 µs per warm step at a recording premium of 108 µs. Both paired rounds improved end to end. The separate timing of draft work explains only part of the total wall-time change. The [offline audit](tools/coding_suite/replay.py) reconstructs the rates and uncertainty intervals from the task tables.

## Projection arithmetic and coding quality

The [two projection experiments](docs/BENCHMARKS.md#selective-fast-math-and-fp32-matrix-projections) both passed the native numerical suite on four seeds. Both lost executable coding checks. The release uses safe arithmetic throughout. The [experimental branch](https://github.com/mhudecheck/qwen4_a3b_mac/blob/8375b5a/docs/PROJECTION_TRIALS.md) has the two trial options for reproduction.

| Arithmetic change | Wall tok/s | Tokens per cycle | Coding checks | Held out | Replies changed |
|---|---:|---:|---:|---:|---:|
| Selective fast math | 181.14 → 174.24 | 4.27 → 4.08 | 31 → 28 | 9 → 9 | 29/36 |
| FP32 matrix QSA for 6–8 rows | 173.54 → 172.74 | 4.27 → 4.16 | 31 → 23 | 9 → 5 | 27/36 |

The [new compilation API](include/qwen4/metal4_runtime.hpp) allows individual kernels in a shared Metal file to use fast math. The trial left ranking and recurrent state updates precise. It saved less than 0.1 ms on the average eight-row verifier call while adding 96 verifier cycles across the suite.

In QSA, retaining FP32 bias and weight reconstruction reduced the [maximum projection error](docs/reference/qsa-matrix-precision.csv) by about 31 times. The order of accumulation still changed. The eight-row verifier took 0.46 ms less, but two replies ran to the cap. Only 23 answers passed. Passing throughput fell from 137.72 to 82.55 tok/s. Future projection changes should compare the first differing token and the cost of producing a working answer alongside the kernel latency.

## Draft training and the cost of a second choice

**The new fit changes which tokens the draft proposes without improving coding throughput reliably.** The [offline collector and training tools](tools/draft_distill/README.md) adapt the hidden projection, both token codebooks and the last MLP down projection. All parameters merge into the existing file layout. Only the separate collector build can record features. It checks the full prepared token sequence, seed and length limit. The regular worker returned to service at an idle boundary and passed all three direct Pi checks.

The [training and validation results](docs/BENCHMARKS.md#joint-dflash2-selector-and-final-layer-fit) explain why the model stayed unchanged. The new training set used 64 prompts, and validation used 16 more. They cover programming and general writing separately from the coding benchmark. On fixed validation prefixes, the fit reduced conditional KL from 0.728 to 0.654 and gained four accepted tokens in 705 cycles. This replay cannot reproduce changes in future candidate lists and contexts.

| Fresh 36-task run | Wall tok/s | GPU tok/s | Passing tok/s | Cycles | Checks | Held out |
|---|---:|---:|---:|---:|---:|---:|
| [Regular draft](docs/reference/draft-distill-control.csv) | 180.59 | 194.76 | 143.31 | 1,973 | 31/36 | 9/12 |
| [Joint fit](docs/reference/draft-distill-trial.csv) | 180.95 | 193.58 | 143.60 | 1,991 | 31/36 | 9/12 |

Both runs produced identical answers. Wall time fell by 91 ms across all 36 tasks, while GPU work increased by 263 ms. The 95% paired task interval for throughput change spans −1.10% to +1.61%. Only seven tasks needed fewer verification cycles. The next fit should account for the cost of every proposed row and evaluate fresh completions before deployment.

The [second-choice replay](docs/BENCHMARKS.md#two-choices-at-a-confidence-cut) found another constraint. A tight top-two split triggered 58 times on the 705 validation cycles, but only 26 of those prefixes were correct up to the proposed fork. Eleven second choices matched the teacher. A branch implementation must also pay for the other 47 attempts and preserve causal state across both continuations. These counts measure opportunities, with no measured speedup yet.

## Verification after the throughput review

The production host suite passed 68/68 with Python 3.12 and NumPy. The default environment passed 60 and skipped eight. After integrating the host profiler the experimental suite passed 93/93 with NumPy, up from 90 tests before integration. The default environment passed 73 and skipped 20. All three recurrent-selector tests passed separately. The experimental GPU passed 416 numerical checks over four seeds and a final 104/104 on seed 0 after integration. The regular worker returned the expected marker, integer and compact JSON through Pi after the final idle-boundary restart. The listener uses the production executable and the original Kitani weights. Nine temporary checkpoint files totaling 144,496,263,168 bytes were removed after their comparisons.

GitHub's macOS builds passed for the [production code and results](https://github.com/mhudecheck/qwen4_a3b_mac/actions/runs/48916095113) and the [integrated experimental branch](https://github.com/mhudecheck/qwen4_a3b_mac/actions/runs/48916095425). These hosted checks cover compilation and host tests. All GPU and checkpoint results above came from the local M5 Pro.

## Remaining work

1. **Reduce target cost and improve accepted tokens per cycle together.** The instrumented stage profile makes routed experts the largest measured target block at eight rows. Packing another expert input layout increased isolated gate/up time by 2.20%, including the transpose. An earlier held-out replay capped out at an estimated 262.0 tok/s even with perfect proposals at the available widths and the costs used in that replay. Wider drafts, branch verification and learned suffix predictors need fresh trajectory benchmarks with executable checks before they can justify a release. [Stage profile](docs/BENCHMARKS.md#time-by-native-verifier-stage) · [DeltaNet and expert packing](docs/BENCHMARKS.md#packing-deltanet-verifier-matrix-operands) · [Held-out replay](docs/BENCHMARKS.md#direct-block-prediction-from-target-activations)
2. **Reduce time outside GPU execution.** In separate 36-task runs the difference between wall and GPU decode time ranged from 2.58 to 5.52 seconds. A scheduling override produced nearly identical held-out rates. Caching exact selector rows cut candidate selection time by 39.16% and raised paired throughput by 1.34%, with a 95% task-bootstrap interval of +0.43% to +2.35%. Draft replay also improved paired throughput by 0.57%. Next, separate submission delays from time waiting for completion and measure variation over multiple paired rounds. [Host timing](docs/BENCHMARKS.md#tiled-neural-engine-transfers) · [Cache comparison](docs/BENCHMARKS.md#caching-dflash2-selector-rows)
3. **Measure Neural Engine work on the full critical path.** Keep coverage for package binding, device placement, fallback and checkpoint numerical parity. Future groups of operations need to offset Core ML submission, conversion and transfer costs while retaining held-out completion quality. [Neural Engine trials](docs/BENCHMARKS.md#dedicated-neural-engine-during-generation)
4. **Preserve reproducibility across machines.** The release tables and checker can now be audited from a clean checkout. Repeating inference still requires the fitted model files. Record model digests, OS, compiler, power state and exact server flags on each run. The same-process paired experiment used a private diagnostic binary. A tracked build option for alternating between implementations would let another M5 owner repeat that comparison. Keep real requests out of diagnostic traces. [Runner](tools/coding_suite/README.md) · [CI workflow](.github/workflows/build.yml) · [Refactor plan](docs/IMPLEMENTATION_PLAN.md)

## Checking the release locally

The first three commands audit the published results and test the fixtures without loading model weights. The remaining commands check the local listener, test strict responses with a fixed system prompt and open Pi. For a fresh 36-task run, see the [exact launch flags, artifacts and benchmark command](tools/coding_suite/README.md#measure-the-running-profile). Keep one full-size worker on this 24 GiB machine. Run checkpoint-backed tests separately from interactive inference. [Manual release gates](docs/RELEASE_CHECKS.md#manual-m5-gates)

```sh
python3 -B tools/coding_suite/bench.py --csv docs/reference/precision-production.csv --compare docs/reference/draft-distill-control.csv
python3 -B tools/coding_suite/replay.py
make test-coding-suite
curl -fsS http://127.0.0.1:8080/health
python3 -B tests/pi_smoke.py --direct
pi --provider local-qwen4 --model qwen4-35b-a3b-kitani-uncensored
```
