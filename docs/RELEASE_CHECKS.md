# Release checks

The hosted arm64 workflow verifies the SDK and required frameworks, builds the engine and packers, checks public headers individually, and runs the host tests. GPU verification and inference benchmarks run separately on a local M5 Pro.

## Current M5 Pro results

| Check | Result |
|---|---|
| [Full-vocabulary release](reference/release-6d6f2b4.csv) | 101/101 native numerical checks, Metal compilation and recovery, all headers, 100 stable verifier reset tests, real-checkpoint rollback and fresh-prompt logits, and 3/3 Pi checks passed. 31/36 coding checks and 9/12 held out. The 23,559-token prompt reproduced the expected 637-token reply. |
| [Optional screen](reference/screen-6d6f2b4.csv) | 187.86 wall tok/s. All 36 answers matched the release. The release leaves retrieval off unless explicitly requested. [Paired test](BENCHMARKS.md#screening-the-greedy-target-vocabulary) |
| [Verifier command reuse](../wiki.md#reusing-verifier-commands-across-fresh-prompts) | The timing build logged the expected reuse state on 72/72 fresh prompts. The number of recorded verifier segments fell from 2,055 to 449. |
| [All-layer pack and refit](BENCHMARKS.md#target-specific-draft-and-coding-evaluation) | All 89 host checks passed with Python 3.12 and NumPy. The default interpreter skipped 19. The regular and collector binaries matched their pre-port digests. The [main build](https://github.com/mhudecheck/qwen4_a3b_mac/actions/runs/48919649739) and [integration build](https://github.com/mhudecheck/qwen4_a3b_mac/actions/runs/48919421507) passed. The new target missed the accuracy threshold. Original weights restored. |
| [Live Pi release](reference/release-c18dada.csv) | All three fixed prompts passed. The release reproduced all 36 production replies at 178.47 wall tok/s, 31/36 passing and 9/12 held out. |
| Native engine `c18dada` | All 101 numerical checks passed at each seed 0 through 3. The Q3 gate/up fixture matched every route count at widths two through eight with zero absolute error. Metal compilation and recovery, packer output, bounds, headers, draft shortlist, loop guard and Q3 clipping passed. All 72 Python 3.12 tests passed with NumPy. The default interpreter skipped eight. |
| [Paired workers](BENCHMARKS.md#paired-decode-trials) | All replies matched production for the selector and narrow Q3 changes, and for the separate rollback trial. The [matrix mixer](reference/hc-matrix.csv) lost two checks overall and is excluded. GitHub macOS builds passed for [rollback](https://github.com/mhudecheck/qwen4_a3b_mac/actions/runs/48917811383), [the paired diagnostic](https://github.com/mhudecheck/qwen4_a3b_mac/actions/runs/48917811630) and [the mixer](https://github.com/mhudecheck/qwen4_a3b_mac/actions/runs/48917811160). |
| Production adapter and diagnostic build `6140a2c` | Production executable unchanged. All 68 Python 3.12 tests passed with NumPy. The default interpreter skipped eight. The final fixed-prompt Pi smoke test passed 3/3. Four instrumented captures reproduced all 36 replies, each with 1,973 cycles. [Timing audit](../wiki.md#accounting-for-time-outside-the-gpu) |
| Explicit code-block stop | [32/36 and 9/12 held out](reference/fence-stop.csv) with the original prompts. The extra system instruction scored 24/36. Opt-in only. |
| Experimental kernels and weights | [Q2 paired down](reference/q2-paired.csv) passed numerical verification on four seeds. [Direct BF16 layer 0](reference/precision-bf16-layer0.csv) and the [causal selector](../wiki.md#paired-q2-and-causal-drafting) missed the release criteria. |
| Restored native worker `36f0864` | The [production run](reference/precision-production.csv) matched every prior reply, length, stop reason and verdict at 145.75 wall and 157.39 GPU tok/s. [Same-weight checks](../wiki.md#same-weight-speed-check) |
| Expert precision | [Three trials](BENCHMARKS.md#mixed-expert-precision-on-real-weights) scored 24/36, 29/36 and 27/36. Keep the regular Kitani weights at 31/36 and 9/12 held out. The native profiler completed 40 layers. Both test files matched all 971 intended tensor payloads. |
| Experimental numerical tests at `774b397` | Seeds 0, 1, 2 and 3 each passed 104/104, including Q2 verification at widths 1–8, routed and grouped FWHT, and grouped Q2 prefill across tile boundaries. The Metal compiler, CPU contracts, suffix lookup and clipping tests passed. |
| Native profile at `8f0e319` | The [regular worker](reference/draft-distill-control.csv) passed 31/36 and 9/12 held out at 180.59 wall and 194.76 GPU tok/s. All replies matched `fe673c3`. The restored worker passed the three fixed-prompt Pi checks. |
| Offline draft fit | [Recorded results](BENCHMARKS.md#joint-dflash2-selector-and-final-layer-fit) reproduce 11,670 teacher winners, 3,574 acceptance and width pairs and byte-identical repacked files. The [trial](reference/draft-distill-trial.csv) matched all 36 replies but used 18 more cycles. The regular engine contains no collector. |
| Native release `fe673c3` | The [36-task table](reference/strict-fe673c3.csv) matched all prior replies. It passed 31/36 and 9/12 held out, at 175.64 wall, 191.03 GPU and 139.38 passing tok/s. The strict compiler and bounded context parking checks passed. |
| Projection experiments | The [two coding trials](BENCHMARKS.md#selective-fast-math-and-fp32-matrix-projections) failed the quality gate at 28/36 and 23/36. Both remain outside the release. The timing checker now handles capped replies and rejects unexpected token counts. |
| Draft replay release `aafb392` | The [first run](reference/draft-aafb392.csv) passed 31/36 including 9/12 held out at 168.63 wall and 179.88 GPU tok/s. The [repeat](reference/draft-aafb392-repeat.csv) reached 175.58 wall and 188.70 GPU tok/s with identical replies. The [paired draft trial](BENCHMARKS.md#replaying-metal-commands-during-speculative-decoding) reproduced all 72 replies and improved wall throughput by 0.57%. Rollback replay stayed on its experiment branch. |
| Cold coding at `aafb392` | The same 637-token answer passed at 139.79 decode tok/s after 23,559 new input tokens. Neural Engine Engram and draft projections handled 23,552 and 2,840 rows. Context parking and Neural Engine checkpoint replay passed before the native worker started. |
| Pi at `aafb392` | The standard provider reached the updated native worker. With Pi’s default system context the exact reply test passed 2/3, missing compact JSON. In a separate directory a reply also went beyond the requested `PI_READY` marker. With the test’s fixed system prompt all three checks passed. [Pi test](../tests/pi_smoke.py) |
| Expert release `717ed57` | The [36-task table](reference/experts-717ed57.csv) matched every audit reply and passed 31/36 and 9/12 held out. Decode reached 179.08 wall, 193.18 GPU and 142.12 passing tok/s. Pi returned `PI_READY` after an idle-boundary restart. |
| Expert kernels | All [84 fixtures](reference/q3-expert-routes.csv) and [72 wider gate/up repeats](reference/q3-gate-wide.csv) agreed byte for byte. The [paired comparison](BENCHMARKS.md#routing-and-input-reuse-at-717ed57) preserved all 72 answers and 3,946 verifier cycles per arm. |
| Cold coding at `717ed57` | All 23,559 prompt tokens were new. The same 637-token answer passed at 146.41 decode tok/s with both Neural Engine projections active. Context parking, rollback, sequence reset and checkpoint replay passed before the worker loaded. |
| Audit release `9b6ad69` | The [fresh coding table](reference/audit-9b6ad69.csv) passed 31/36 and 9/12 held out at 176.12 wall tok/s and 139.76 passing tok/s. All 36 digests, lengths, finish reasons and verdicts matched `17758c6`. [Separate parked measurement](BENCHMARKS.md#audit-release-on-the-m5-pro) |
| Native Metal verification | Seeds 0, 1, 2 and 3 each passed 101/101 on `717ed57`, `aafb392`, `fe673c3` and `8f0e319`. Tests cover draft command reuse across positions, prefix lengths and shortlist changes, all route multiplicities at widths two through eight, over-dispatched grids, row-specific penalties, selector cache collisions and exact top-k IDs. [Seed 2 investigation](#seed-2-penalized-top-k) |
| Production at `36f0864` | All nine Pi checks passed across three rounds. Python 3.12 with NumPy passed 65/65. The default interpreter passed 57 and skipped eight. All four M5 seeds passed 101/101. |
| Experimental Python tests | Python 3.12 with NumPy passed 85/85, including checkpoint overlays, quantization, allocation, draft training and serving. The default interpreter passed 69 and skipped 16. |
| Host and HTTP regressions | Public headers, reasoning guard, draft shortlist, bounds and packer checks passed. HTTP tests cover XML indentation, bounded chunked uploads, clean disconnects, cross-batch stops, retry scope and fast profile selection. |
| Runtime and shader helpers | `build/test-metal-compile` passed compiler error ordering, failure recovery and stable pipeline IDs. All centered and uncentered Q4 nibbles matched, including signed extremes. Both sigmoid paths passed saturation and special-value checks. |
| Prefill caps | `build/test-context-parking` passed. The initial regression test compared different chunk schedules and failed exact logit equality. Cold widths 4 and 8 differed by up to 0.000402018. At each fixed width the restored result matched the corresponding cold run exactly. Callback positions confirmed that a capped prompt leaves the normal limit intact. |
| Earlier Pi smoke after restart | The health check returned the expected Kitani profile. Pi printed `PI_READY`. A stop string cut the reply to `RED` and two seed-421 requests with temperature 0.6, presence penalty 0.1 and repeat penalty 1.05 returned the same sequence from 1 to 12. |
| Checkpoint continuation | The real Kitani hybrid, fitted Q4 draft, v2 Engram and Neural Engine context package passed `build/test-ane-draft-resume`, including a speculative step after extending a restored prefix. |
| Optional clipping | All 2,048 synthetic Q3 groups matched the exhaustive grid minimum. [Decoded Q3 and Q4 wire results](BENCHMARKS.md#optional-clipping-during-packing) |
| Coding suite audit | All 36 reference solutions passed, and all 84 negative controls failed as expected. The [tracked checker](../tools/coding_suite/README.md) reproduced the 31/36 release score. Reply digests, lengths, finish reasons and verdicts matched across all three release tables. |
| Native fresh coding | The paired cutoff comparison reached 177.88 pooled decode tok/s and 141.16 passing tok/s at 0.45, versus 176.65 and 140.19 at 0.40. All 36 replies matched exactly, and the same 31 passed, including nine held-out tasks. |
| Cold coding from 3,431 to 23,559 input tokens | All six checks passed. Pooled decode reached 144.75 tok/s. |
| Native reasoning guard and retry | Guard unit test and Pi streaming smoke passed. Live retry preserved the requested integer, JSON, SQL and tool call in the successful cases. The tool call needed a larger output cap in this test. |
| Two-pass longer drafts | The native shadow worker matched all 36 production responses. Proposal acceptance and the timing replay favored the seven-proposal production path. |
| Two-candidate draft fork | All 36 shadow responses matched. The selected branch policies offered no held-out throughput gain in replay. The shared DeltaNet recurrence took 52.5–54.7% of the GPU time for two independent paths. |
| Trained draft after restart | The cold 23,559-token coding request produced the same passing 637-token answer at 147.60 decode tok/s. Both Neural Engine projections and Pi streaming passed. |
| Consistent prompt-copy probe | All 222 compared target activations matched across the original and fitted drafts. A 969-token verbatim code copy returned the full source at 578.77 decode tok/s. |
| Confidence cutoff after restart | The cold 23,559-token coding request returned the same passing 637-token answer at 146.32 decode tok/s. Both Neural Engine paths and streaming passed. |
| Shared Q4 key and value loads through 256 tokens | All 63 isolated fixtures matched bit for bit. Median attention-plus-merge GPU time fell by 15.12%. The paired full-suite rates were 177.86 and 177.81 tok/s with identical replies and 31/36 executable checks passing. |
| Medium-context attention after restart | The cold 23,559-token prompt produced the same passing 637-token reply at 144.97 decode tok/s. Both Neural Engine projections and Pi streaming passed. |
| Attention pairs at split boundaries | All 68 isolated crossing fixtures matched bit for bit. The paired full-suite rates were 177.73 and 177.92 tok/s with identical replies and the same 31 executable passes. The cold 23,559-token check passed at 146.88 tok/s with both Neural Engine projections. |
| Specialized dense Q4 attention | All 126 isolated fixtures matched bit for bit. Median attention-plus-merge GPU time fell by 17.64%. The paired coding rates were 177.62 and 178.07 tok/s, with identical replies and the same 31 executable passes. |
| Dense specialization after restart | The cold 23,559-token request returned the identical passing reply at 146.39 tok/s with both Neural Engine projections. |
| Packed full-vocabulary verification | All 87 recorded activation rows preserved the winning token and nonfinite status. The paired coding rates were 177.68 and 180.84 tok/s, with identical replies and the same 31 executable passes. |
| Packed vocabulary head after restart | The cold 23,559-token request returned the identical passing reply at 146.39 tok/s with both Neural Engine projections. |
| Packed DeltaNet verifier | All 21 isolated fixtures matched bit for bit, with a 5.84% median GPU time reduction. The paired coding rates were 180.50 and 182.41 tok/s, with identical replies and the same 31 executable passes. |
| Packed DeltaNet verifier after restart | The cold 23,559-token request returned the identical passing reply at 149.34 tok/s with both Neural Engine projections. |
| Packed QSA verifier projection | All 21 isolated fixtures matched bit for bit, with a 22.99% median GPU time reduction. The paired live rates were 177.86 and 179.78 tok/s. All 36 replies matched, including the same 31 passes. |
| Packed QSA after restart | The cold 23,559-token request returned the same passing reply at 150.95 tok/s with both Neural Engine projections. Streaming passed. |
| Tiled Neural Engine transfers | All 32 draft and 35 Engram widths matched the original outputs bit for bit. Both checkpoint-specific tests passed, including all partial draft tiles, compact and padded Engram, weight binding and Neural Engine placement. |
| Combined release `b6dd040` | Seeds 0 and 1 passed 97/97. The native Pi worker matched all 36 coding replies with 31 passing checks at 171.71 wall decode tok/s. Cold coding passed at 141.22 tok/s with both Neural Engine paths. Streaming passed. |
| DFlash2 selector cache | Collision, replacement and direct-score comparisons passed. The paired coding rates were 176.68 and 179.05 tok/s, with matching text, usage, finish reasons and pass results on all 36 tasks. |
| Deployed release `ef61979` | Seeds 0 and 1 passed 97/97. The worker decoded at 173.94 tok/s with 31/36 checks passing, including 9/12 held out. All replies matched the earlier DeltaNet peak. The cold 23,559-token check passed at 145.81 tok/s with both Neural Engine paths. Pi streaming passed. |
| Parallel hyperconnection mixer `788d3a2` | The regression compared two through sixteen rows with independent one-row calls and checked inactive rows. All 84 isolated verifier fixtures matched. Paired decode rose from 172.21 to 175.15 tok/s across 36 identical coding replies. The cold check passed at 146.38 tok/s. |
| Strided Neural Engine output `63d6486` | The complete five-layer K/V ring matched after partial acceptance and wraparound. The real-checkpoint restore and sequence reset test passed. All 36 replies matched at 169.35 tok/s, with 31 passes and 9/12 held out. The cold check passed at 145.99 tok/s. Pi streaming passed. |
| Q3 gate/up specialization at `17758c6` | All 84 isolated fixtures matched. The live comparison reached 174.54 wall tok/s versus 172.83 with the general kernel. Both rounds matched on all 36 responses. The deployed worker reached 180.12 wall tok/s and 142.94 passing tok/s. The cold check passed at 147.21 tok/s with both Neural Engine paths. Pi streaming passed. |

The [expert comparison](BENCHMARKS.md#parallel-q3-expert-activation-and-scatter) includes two paired rounds and [release measurements](reference/experts-17758c6.csv). Other tables cover [hyperconnection mixing](BENCHMARKS.md#parallel-hyperconnection-mixing), [DFlash2 selection](BENCHMARKS.md#caching-dflash2-selector-rows), [Neural Engine output](BENCHMARKS.md#reading-committed-neural-engine-rows-in-place), [QSA verification](BENCHMARKS.md#packing-qsa-projection-activations) and [reasoning retries](BENCHMARKS.md#integrated-server-validation). Per-task results are available for the [selector](reference/selector-ef61979.csv) and [mixer](reference/mixer-63d6486.csv) comparisons.

### Seed 2 penalized top-k

`./build/qwen4_m5 verify --seed 2` on `ef61979` failed one strict ID comparison. A separate diagnostic build logged the FP32 reference and Metal scores for the eight-row, top-64 fixture. On row 2 the same two IDs swapped order at zero-based positions 45 and 46.

| Token ID | CPU reference score | GPU score | CPU index | GPU index |
|---|---:|---:|---:|---:|
| 376 | 0.1052491143 | 0.1052490771 | 45 | 46 |
| 3428 | 0.1052490398 | 0.1052490994 | 46 | 45 |

The reference separated these scores by about 7.45 × 10⁻⁸. The GPU reversed their order by about 2.23 × 10⁻⁸. This pair sits below the default top-20 cutoff. The Q4 fixture uses power-of-two units. Its decoded weights and centered biases are exactly representable in FP16. The reference previously accumulated 2,048 terms in serial FP32 order. The updated oracle accumulates in FP64 and rounds once to FP32 before applying the original penalties. The GPU order agrees with this reference on all four seeds. Seed 2's maximum absolute error for this test is 5.22 × 10⁻⁸. The test still requires every selected ID in order, including ranks 45 and 46. No tolerance changed. Real checkpoint weights can have additional FP16 rounding error. Greedy coding results alone cannot establish parity for wider sampled distributions.

## Earlier M5 Pro qualification

Measured on an M5 Pro with 24 GiB unified memory, macOS 26.6.2 and SDK 26.5. A clean source snapshot built independently of the live server.

| Check | Result |
|---|---|
| Engine, three packers and standalone public headers | Pass from a clean source snapshot |
| Comparison bounds, reasoning loop guard, draft shortlist and packer output | Pass |
| Python unit tests | 40/40 passed with NumPy. The default environment passed 38 and skipped the two NumPy-dependent Kitani tests. |
| Audit release `9b6ad69` | The [fresh coding table](reference/audit-9b6ad69.csv) passed 31/36 and 9/12 held out at 176.12 wall tok/s and 139.76 passing tok/s. All 36 digests, lengths, finish reasons and verdicts matched `17758c6`. [Separate parked measurement](BENCHMARKS.md#audit-release-on-the-m5-pro) |
| Native Metal verification | 92/92 passed with the default seed |
| Neural Engine draft context and verifier overlap | The checkpoint binding and projection passed. Projected prefixes matched bit for bit across verifier widths, and all 36 coding responses matched the previous profile. |
| Q3 expert arithmetic across route multiplicities | Same-expert output matched bit for bit. The previous shader failed the new regression. |
| Four live coding tasks | 8/8 passed across two rounds |
| 36-task native coding comparison | 25/36 passed, up from 24/36. Seven of the 12 held-out tasks passed. |
| 23,559-token coding prompt with both Neural Engine packages | The implementation passed its checks. The full response stopped at 770 tokens with a larger output cap. |

The [benchmark tables](BENCHMARKS.md#overlapping-draft-context-with-target-verification) include the two verifier changes, workload results and effect of the output cap.

## Checking Pi response boundaries

Run these commands with the native adapter listening and Pi’s local Kitani provider configured. Both cases disable extensions, model tools and thinking, use a temporary working directory and require an exact match after trimming exterior whitespace. The first uses the ordinary Pi system context. The second supplies a fixed system prompt for this subprocess only. A pass in one mode does not establish a pass in the other.

```sh
python3 -B tests/pi_smoke.py
python3 -B tests/pi_smoke.py --direct
```

## Manual M5 gates

From the repository root on the target device, archive the command outputs, `git rev-parse HEAD`, OS/build SDK/compiler/device, and checkpoint hashes with the release. Use new output directories for each run. Record each gate as PASS, FAIL, or NOT RUN. Do not publish a parity claim on a failed or missing parity gate.

```
make clean && make -j4 && make check-headers && make test
make test                             # repeat default suite
for s in 0 1 2 3; do
  QWEN4_VERIFY_METRICS=1 ./build/qwen4_m5 verify --seed "$s" > "verify-$s.log" 2> "bounds-$s.log" || exit 1
done
make bench                            # checkpoint-free synthetic benchmark
bash tools/benchmark_tokens.sh /tmp/qwen-release-bench
bash tools/check_decode_parity.sh /tmp/qwen-release-short-parity
make build/test-mtp-parity
./build/test-mtp-parity models/qwen4_a3b_hybrid_q3e.q4m5 models/qwen4_a3b_4bit_v2.engram models/qwen4_a3b_4bit_mtp.q4m5
```

The checkpoint gates require the packed checkpoints in [BENCHMARKS.md](BENCHMARKS.md). The final gate compares **stdout token IDs**, not times; it also checks that the draft accepted and rejected candidates. An all-accepted repetitive workload cannot certify rollback parity. Check `SKIP` lines, not just process exit codes. Archive raw logs separately from source control.

## Implementation baseline and results

Baseline `af766c4`, Apple M5 Pro, macOS 26.6.2, arm64 Apple clang 21.0.0, CLT SDK 26.5, deployment target 26.0. The baseline ran a clean build, header checks and two passes of all 83 named synthetic cases (seed 0, default absolute `1e-4`, relative `1e-3`). No real checkpoints are needed for these cases.

| Gate | Local result |
|---|---|
| Clean/incremental build, header checks, out-of-bound perturbation | PASS. The perturbation test accepts the exact near-zero bound and rejects the next representable float. |
| Default GPU suite twice, additional seeds 1, 2, 3 | PASS, 83 named cases per run. Default suite names and order match baseline. |
| Synthetic benchmark | PASS for executed cases. The driver explicitly skips synthetic MTP speculative verification. |
| Packed repeated-token prefill/decode and prefix restore | PASS. 256 copies of ID 846 yielded 24 copies of 846 for greedy and DFlash2. Baseline and refactor agreed. Restore processed one appended input token and matched cold output `198,262,220,16` for the extended prompt. |
| Two-token checkpoint repeatability and cross-mode parity | **PASS with the default verifier** after the correction below. Failed before the fix; `--parallel-verify` is not an exact-parity mode. |
| Hosted GitHub job | NOT RUN locally. YAML parsed and component build/header/bounds commands exercised on M5. |

### Two-token parity finding and correction

[Recorded token IDs and per-run timings](decode-parity-baseline.json) preserve both the original and post-refactor observations.

`--tokens 248045,846 --steps 24 --ignore-eos --max-context 512 --prefill-chunk 32 --kv-cache q4` with the exact artifacts in BENCHMARKS.md. Baseline greedy runs began `271,198,12,2014` and `271,198,12,198`; DFlash2 accepted 12/32 and 5/49 drafts. The baseline greedy decode measurements were 242.842 and 238.468 ms; DFlash2 was 268.709 and 398.097 ms, **not** a like-for-like performance comparison because the generated sequences differed. After the split, two greedy runs diverged at output 6 and a speculative run differed from greedy at output 4. A diagnostic with fixed input history also observed changes in full logits between repeated prefills followed by decode; merely formatting argmax output differently will not resolve this. A fixed-history, per-stage capture isolated the first difference at the layer-0 DeltaNet output: the stream elements were identical, but their accumulated squared norm differed by `1.49e-8`. The next HC mix already differed by `1.91e-6`. Floating-point atomics do not specify reduction order.

Decode now re-reduces the stored streams in fixed order before consuming a squared norm. That made repeated runs of each verifier agree, **but did not** make the parallel verifier agree with greedy: on the short prompt the two stable sequences still differed at token 4, and changing draft batch size also changed the result. The default therefore checks each draft candidate with the ordinary single-token target, stopping at the first disagreement and committing only the accepted prefix plus the target prediction. This preserves exact target semantics, not the throughput benefit of parallel verification. `--parallel-verify` keeps batched verification and rollback available as an explicit speed/rounding tradeoff.

Post-fix the two greedy and two default DFlash2 runs returned the same 24 IDs; one DFlash2 run accepted 6/50 candidates. Default MTP and n-gram matched those IDs too. The MTP public-API check covers full logits and context limits. Results establish parity on these fixtures, not every device, OS or checkpoint.

### Tolerance calibration

`max_bound_ratio` is the largest `abs(actual−expected) / (factor × (abs_tol + rel_tol × abs(expected)))` across a case; above 1 fails. `near_zero_abs` is the maximum absolute error for `abs(expected) <= abs_tol`. Exact ID checks are separate. Diagnostics cover the existing short, long, partial chunk and rollback fixtures, not arbitrary checkpoints.

Two failures surfaced with extra seeds. Both reproduced on baseline source with only the seed-selection CLI added:

- **Seed 1, QSA compressed keys:** CPU originally pooled FP32 projections while the shader pools stored FP16 raw keys. The compression-only CPU fixture now rounds the independently projected raw keys before pooling across chunks. The independent FP32 end-to-end attention and exact selection checks remain intact. No threshold changed. At the previously failing boundary the measured bound ratio was 0.108 after correction.
- **Seed 3, DFlash2 Q4, short-context normalized hidden state:** five draft layers against FP32 produced `0.022805` vs `0.021341`, element 8861. With factor 12 the maximum ratio was 1.00531 (required factor about 12.064). Only this Q4 short-context hidden-state check uses 12.25; Q4 projection and wraparound retain 12 and FP16 retains 4. Q4 MPP matmuls round operands to half, so this is not a bit-exact FP32 path. Global defaults, token IDs, Top-16 ordering, and rollback checks were not relaxed.

Measured post-calibration maxima for the combined five-layer DFlash2 case:

| Seed | Max bound ratio | Near-zero max abs |
|---:|---:|---:|
| 0 | 0.565 | 0.0000641 |
| 1 | 0.116 | 0 |
| 2 | 0.201 | 0.0000302 |
| 3 | 0.985 | 0.0000760 |

### Refactor boundary

The [engine split](../wiki.md#engine-structure-and-routed-expert-review) at `6ac5b4e` passed a separate build and all 100 prior seed-one checks before the kernel changes. Checkpoint mapping, target verification, MTP and DFlash2 now compile independently. Five GPU integration suites live in `src/verify/` alongside shared fixtures and CPU reference helpers. The shared plans and pipeline declarations are private to `src/`. The public engine API stayed unchanged. No implementation file includes another implementation file.
