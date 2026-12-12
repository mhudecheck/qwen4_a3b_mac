# Measuring prefill and decode on M5

The README matrix was rerun on commit `b1095d6` under clean thermal conditions (`pmset -g therm`). `--max-context 131072` reserves capacity; it does not mean 131,072 tokens were supplied (actual prompt lengths are listed in each row: 1,024 / 4,096 / 7,712 tokens for prefill, and 35 / 47 / 55 / 107 tokens + 255 decoded tokens for decode). Do not infer sustained speed at a full window or compare those figures to other engines without matching workloads.

## Repeatable reference workload

From the repository root, build and pack the three checkpoints as described in the README. Run `bash tools/benchmark_tokens.sh /tmp/qwen-run-01` (use a fresh output directory). This runs native CLI inference, not HTTP or tokenization. It saves exact commands, input and output IDs, machine/toolchain details and raw timings, then fails on mismatched IDs. Run without other GPU jobs, on the same power profile; record thermal conditions before each series (`pmset -g therm` where available). Do not include the warm-up in the range. The script starts a new process per run; neither OS file cache nor GPU frequency is forced cold. It also checks a second serve request that restores a 256-token prefix and prefills one new token.

The prompt is token `846` repeated 256 times, context capacity 512, prefill chunk 32, Q4 KV, 24 requested outputs, EOS ignored. Prefill yields the first token; the CLI times **23** subsequent decoded outputs. Compare `none` against `dflash2` (K=3, shortlist 32,768). This intentionally repetitive case is a reproducibility check, **not** a proxy for coding or prose throughput. Use separate prompt files for those claims. To reproduce a partial-rejection stress case replace `--tokens` in a saved command with `248045,846`; see the parity correction in [release checks](RELEASE_CHECKS.md).

### Example measured rows (default greedy-equivalent verification, `b1095d6`)

Apple M5 Pro, macOS 26.6.2, Apple clang 21.0.0, build SDK 26.5 (`/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk`; `xcrun --show-sdk-version` alone reported 27.0), thermal clean (`pmset -g therm`: no thermal or performance warning recorded), one unreported warm-up followed by three runs per mode (`bash tools/benchmark_tokens.sh`). Range is min–max, not a confidence interval. Prefill GPU TPS is `256000 / gpu_ms`; wall TPS includes host work. Load time is separate.

| Mode | Actual prompt / capacity | Prefill wall tok/s | Prefill GPU tok/s | Decode wall tok/s | Decode GPU tok/s |
|---|---|---:|---:|---:|---:|
| none | 256 / 512 | 389.57–391.45 | 571.2–573.5 | 93.29–95.21 | 96.44–97.67 |
| DFlash2 (`greedy`) | 256 / 512 | 376.78–385.00 | 554.3–568.6 | 89.00–89.51 | 92.45–92.97 |

The README `131,072`-capacity matrix was freshly rerun on commit `b1095d6` under the same clean thermal state, comparing both `verifier=greedy` (default) and `--parallel-verify` (high-throughput batched verification; repeatable per mode, may differ from `M=1` at near-ties). Do not use `--parallel-verify` for the exact-parity gate.

Exact packed artifacts (SHA-256; upstream download revisions were not recorded):

```
7223d3b845f6a3a99a34ad974498e32e6fa6c3418f5f73a7504d51ef5eba0bba  qwen4_a3b_hybrid_q3e.q4m5
9016cc988cb8e2ddf93c70f79e7a1cd65cbdbfcbb8ad18d6a5ebf282a7f0a048  qwen4_a3b_4bit_v2.engram
c868f341af32203ee2b1216978bc48b09ba0d7f58fd0890373462c68f5573781  qwen4_a3b_dflash2_q4.q4m5
```

For new results publish the repository commit, packed hashes, prompt file, actual cached prefix and new input lengths, accepted/drafted counts, all measured runs and skipped cases. Report cold-start or server latency separately. `make bench` is a synthetic microbenchmark, not a substitute for these checkpoint runs. The opt-in `ane-probe` diagnostic detects private framework classes; it does not execute or measure work on the ANE.

## Single-session coding throughput

The [36-task Pi runner](../tools/coding_suite/README.md) uses 12 Python, 12 JavaScript and 12 SQLite prompts. It can also audit the [published per-task results](reference/experts-17758c6.csv) without a model. Across the selector, mixer and expert release tables, all 36 reply hashes, lengths, finish reasons and verdicts matched. The suite contains 24 training tasks and 12 held-out tasks. Native wall decode includes time spent generating unsuccessful answers. Passing throughput counts only tokens in passing replies over that same time. The smaller CLI workload below has different prompts and settings.

`tools/bench_coding.py` runs the repository's native executable with the same prompts for each configuration. It asks for a Python refactor, a new Python implementation, and a SQLite query. The checks execute the returned code on edge cases including disjoint and touching intervals and tied totals. Generated Python runs inside a restricted child process on macOS. A pass requires both correct behavior on these cases and a completed response.

```sh
python3 tools/bench_coding.py \
  --weights models/qwen4_a3b_kitani_uncensored_hybrid_q3e.q4m5 \
  --spec dflash2 --draft-k 7 --min-draft-confidence 0.4 --repeats 3
```

On the 24 GiB M5 Pro this profile produced 138.0 decoded tokens/s across all nine timed responses. Median rates were 134.2 on the refactor, 138.9 on interval merging and 141.3 on SQL. All nine responses passed the executable checks. Each task received one excluded warm-up and three timed requests, a 32,768-token context capacity, a 768-token output limit, temperature zero and thinking off. Wall decode timing excludes prefill and loading and includes speculative drafting, verification and rollback. All generated answer text counts toward the timing. These short tasks measure newly generated code for the 300 decode tok/s goal.

The optional DFlash2 confidence cutoff uses the selector's top-16 logits to estimate how many draft positions to send through the full target. Every emitted proposal still goes through target verification. A cutoff of zero retains the full draft length. Parallel verification already permits rounding differences across batch widths, so changes in the cutoff can change greedy continuations.

With Kitani and the same three prompts, the previous native build using fixed K=3 measured 127.0 decode tok/s. Six of its nine runs passed. Its SQL added an alphabetical tie-breaker inside the ranking window, which gave equal totals different ranks. The earlier 98.9 tok/s Kitani HTTP result includes prompt processing and uses a shorter answer limit. [HTTP comparison](GSQ_RCO.md)

### Verifying code copied from the prompt

For edits that retain substantial portions of a file, `--prompt-lookup-width 64` can reuse the code already in the prompt. If the last 12 tokens match, the Metal target computes a full-vocabulary prediction at each position of the proposed continuation. At a mismatch it restores recurrent, attention and draft state and verifies the shorter prefix again. Freshly written passages use DFlash2. This mode requires parallel DFlash2, temperature zero, presence penalty zero and repetition penalty one. Sampled requests automatically use the ordinary DFlash2 path.

```sh
python3 tools/bench_coding.py \
  --weights models/qwen4_a3b_kitani_uncensored_hybrid_q3e.q4m5 \
  --spec dflash2 --draft-k 7 --min-draft-confidence 0.4 \
  --prompt-lookup-width 64 --tasks offsets edit merge sql --repeats 3
```

The offsets task supplies the repository's tokenizer function and asks it to return character spans while preserving the default behavior and ASCII fast path. Its executable tests check ASCII, whitespace, combining characters, Unicode digits and emoji, plus the keyword-only argument contract.

On the 24 GiB M5 Pro, each task received one warm-up and three timed requests per configuration. Both configurations used the same Kitani weights, K=7 and 0.4 confidence threshold. All 24 timed responses completed and passed their respective checks.

| Native decode workload | Prompt lookup off | Prompt lookup, 64 rows |
|---|---:|---:|
| Tokenizer edit, median tok/s | 195.3 | 253.5 |
| Python deduplication refactor, median tok/s | 137.1 | 132.5 |
| Python interval merger, median tok/s | 139.9 | 139.6 |
| SQLite ranking, median tok/s | 141.8 | 139.3 |
| All four tasks, total decoded tokens / total decode seconds | 157.9 | 170.2 |

The three tokenizer edit runs produced 602 decoded tokens each, at 240.3, 254.8 and 253.5 tok/s. The longer matching spans enabled the 64-row target to reuse its weights across many accepted tokens. In a separate fixed-width trace on the three short coding prompts, four-row target verification took a median 19.5 ms of GPU time per cycle, with 3.13 tokens committed on average. At eight rows, it took 31.4 ms and committed 4.30 tokens on average. Short spans and rejected drafts limit the speed of newly generated code.

The deployed 262,144-token-capacity server uses the same settings with greedy sampling defaults. Arithmetic, strict JSON, SQLite, record retrieval and structured tool calling passed on both the previous and updated endpoints. An actual Pi session returned a working tokenizer edit in 7.72 seconds end to end. That request included Pi startup, prompt processing and a reasoning-loop recovery. The CLI decode measurements above exclude those costs.

### Separate Neural Engine experiment

The optional Core ML probe uses real layer-zero DeltaNet projection weights, local inference, and CPU plus Neural Engine placement. It reports the preferred device from the compiled compute plan, wall time per prediction including submission, and the largest difference against an FP32 matrix product on the dequantized FP16 weights. It requires coremltools and NumPy. This diagnostic operates independently of the Metal generation server.

```sh
python3 tools/profile_ane_projection.py --rows 4 8 16 32
```

Core ML selected the CPU for 4, 8 and 16 rows and the Neural Engine for 32. The 32-row 2048-by-4096 projection took approximately 0.47 ms per prediction. Conventional DFlash2 verification uses at most eight rows. The wider prompt-copy verifier uses the native Metal prefill kernels.

### Dedicated Neural Engine during generation

Two optional Core ML packages execute parts of the native model on the M5 Pro’s dedicated Neural Engine. The Engram package computes the actual target’s layer-1 key and value projections. The DFlash2 package consumes five hidden-state taps from the target, applies the draft FC and RMS normalization, and generates context keys and values for five draft layers. Metal performs RoPE, KV cache updates and full-vocabulary target verification. Both packages are built from the loaded checkpoint tensors. Startup checks their SHA-256 metadata, input/output contracts and Core ML’s selected compute devices.

Export once with coremltools and NumPy available in the Python environment. Normal inference uses the macOS Core ML framework.

```sh
python3 tools/pack_ane_ple.py \
  --weights models/qwen4_a3b_kitani_uncensored_hybrid_q3e.q4m5 \
  --output models/qwen4_a3b_kitani_ple.mlpackage
python3 tools/pack_ane_draft_context.py \
  --weights models/qwen4_a3b_dflash2_q4.q4m5 \
  --output models/qwen4_a3b_dflash2_context.mlpackage
```

The serving flags are `--ane-ple models/qwen4_a3b_kitani_ple.mlpackage` and `--ane-draft-context models/qwen4_a3b_dflash2_context.mlpackage`. They also accept a locally compiled `.mlmodelc`. Native request statistics include `ane_ple_rows` and `ane_draft_rows`, counting rows across prefill and decode, including proposals subsequently rejected. The ANE’s FP16 target projections can change greedy continuations. With a minimum Engram submission size of 32, the SQLite task produced different ranks for tied totals. At 64, all 12 timed responses across the four coding tasks passed. The draft graph passed numerical checks on all ten output projections and rejected a model with one mismatched checkpoint byte.

A Core ML graph also ran one complete eight-row DFlash2 feed-forward block from the serving Q4 draft. The compute plan placed its gate, up and down projections, SiLU and multiplication on the Neural Engine. Over 30 warmed calls, median prediction took 668 µs and the full call including input packing and output unpacking took 690 µs. Metal took 407 µs of GPU time and 613 µs from submission through completion. With layer-zero inputs reconstructed from three coding requests, relative RMS differences from Metal ranged from 0.58% to 0.73%. The serving engine keeps the feed-forward block on Metal.

#### Tiled Neural Engine transfers

Metal stores rows contiguously. The Core ML packages store adjacent positions of one channel together. The host now converts groups of eight adjacent positions, then groups of four, two and one for a partial tile. The same operation moves draft taps to Core ML and returns both packages' projections to the engine. Arrays with a non-unit position stride use scalar indexing.

The paired benchmark used the Kitani Engram and coding-fitted DFlash2 packages. It alternated call order, warmed each implementation five times and timed 39 complete calls per shape. Each measurement includes input preparation, Core ML prediction and conversion of the output back to FP32. All output bytes matched the previous implementation across the 32 draft-context widths and the 35 Engram widths. The new code was faster on 31/32 draft widths and 34/35 Engram widths.

| Neural Engine path | Rows | Original median µs | Tiled median µs |
|---|---:|---:|---:|
| Draft context | 1 | 461.25 | 463.29 |
| Draft context | 4 | 480.83 | 464.67 |
| Draft context | 8 | 512.67 | 466.38 |
| Draft context | 32 | 699.21 | 523.79 |
| Engram | 32 | 594.50 | 536.83 |
| Engram | 35 | 1,031.29 | 976.54 |

Full 32-row calls took 25.09% less time for draft context and 9.70% less for Engram. On the Pi profile the Engram path handles long prefill chunks. Draft-context projection overlaps the final target layers during decode, so the full call savings can exceed the change in request latency.

The uninstrumented worker at `b6dd040` returned the same 36 replies as the earlier DeltaNet control, including token usage, finish reasons and the same 31 passes. It decoded 8,415 tokens in 49.01 seconds, with 12,837 draft-context rows on the Neural Engine. The 23,559-token cold check returned the same 637-token passing reply at 141.22 tok/s. The two Neural Engine paths processed 23,552 Engram and 2,840 draft-context rows. Streaming passed after the restart.

| Fresh coding on the deployed worker | All 36 tasks | Held-out 12 tasks |
|---|---:|---:|
| Wall decode tok/s | 171.71 | 170.37 |
| GPU decode tok/s | 191.89 | 189.64 |
| Passing tok/s | 136.27 | 119.49 |
| Executable checks | 31/36 | 9/12 |

In this run the difference between total wall and GPU decode time was 5.15 seconds, up from 2.58 seconds in the earlier 182.41 tok/s run. A paired diagnostic tested a user-initiated scheduling override for the request thread. Pooled wall throughput moved from 177.36 to 177.88 tok/s while held-out throughput moved from 174.69 to 174.66. In the control, target GPU work took 38.98 seconds across 1,973 cycles and CPU candidate selection took 0.87 seconds. The deployed worker uses the existing scheduling policy.

#### Reading committed Neural Engine rows in place

The five-layer draft produces ten key and value arrays. When the Neural Engine projects a verifier batch before acceptance is known, each array can end with rejected rows. The native worker at `63d6486` records the original row count as the stride between arrays. Metal reads just the accepted prefix of each array, including the anchor. A prefix restore or new set of pending taps invalidates the cached projection.

In the mixer comparison, 793 of 1,971 DFlash2 cycles rejected a suffix. Applying the previous compaction rule to those cycles would move 19,233,792 bytes across 7,137 CPU copies. This estimate excludes the two prompt-copy cycles. It measures the work removed from the host, without attributing a throughput change to it.

| Check on the M5 Pro | Result |
|---|---|
| K/V ring wrap with projected → committed rows of 2 → 1, 8 → 3, 8 → 7, 8 → 8 and 32 → 32 | Bit-identical K and V rings for all five layers compared with compact inputs |
| Checkpoint-backed rollback, prefix restore and sequence reset | Passed, including recomputation after a restore |
| Cold 23,559-token prompt | Same passing 637-token answer at 145.99 decode tok/s, 23,552 Engram rows and 2,840 draft-context rows on the Neural Engine |
| Pi streaming | Passed |

#### A contiguous five-layer draft on the Neural Engine

A Core ML prototype combined all five DFlash2 layers and the selector projection in one prediction. It used eight draft rows, the original Q4 checkpoint weights expanded to FP16, and up to 128 cached context positions. The test replayed 108 native captures from 36 synthetic coding tasks, using the actual embeddings and FP32 Metal KV cache cast to FP16 at the input. All 36 responses from the capture worker matched the serving baseline. Core ML's CPU-plus-Neural Engine compute plan preferred the Neural Engine for all 46 convolutions, ten attention matrix multiplications, five masked softmax operations and the other arithmetic in the FP16 graph. [Inspecting a Core ML compute plan](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode)

| Draft replay path | Median wall ms | Median final hidden relative RMS difference from Metal |
|---|---:|---:|
| Native Metal draft, including shortlist and KV updates | 2.37 | Reference |
| Five-layer Core ML graph | 3.65 | 0.681 |
| Core ML with power-of-two activation scaling | 3.58 | 0.211 |
| Scaled Core ML with dynamic RMS normalization | 3.61 | 0.213 |
| Compact four-bit lookup-table weights, CPU plan | 5.36 | 1.000 |
| Compact four-bit affine weights, CPU plan | 5.31 | 1.000 |

The Core ML timings include input packing and output unpacking. They end at the selector projection, before the vocabulary shortlist computation. In an FP32 reference replay of the first capture, one intermediate reached an absolute value of 173,253, outside FP16's finite range. Its normalized output was within 0.09% relative RMS of Metal on each row. Scaling the residual stream, attention output and MLP computation reduced the graph's numerical error. The two compact exports moved the graph to the CPU and returned zero output in the replay.

On the 108 captured positions, an offline replay kept each native top-16 candidate list fixed and applied the scaled graph's output to the native selector. Both arms accepted 427 proposals in total. They agreed on acceptance length at 91 positions, confidence width at 72 and all seven proposals at 66. The replay holds generation positions fixed. Pi uses the Neural Engine context projection and the Metal draft blocks.

#### Predicting the next draft while the target verifies

An overlap candidate has to predict both the length of the prefix the target will commit and the target's next token. A replay used the native DFlash2 top-16 distributions to rank those pairs. At a proposed rejection, it ranked alternatives to the current draft token. After a fully accepted prefix, it ranked the candidates at the next draft position when available. The held-out split supplied 816 cycles with a recorded successor cycle and enough target labels to check both predictions.

| ANE draft hypotheses per verifier cycle | Correct predictions of the next state | Optimistic decode tok/s |
|---|---:|---:|
| 0 | | 153.36 |
| 1 | 132/816 | 155.84 |
| 2 | 230/816 | 157.74 |
| 4 | 318/816 | 159.49 |
| 8 | 405/816 | 161.27 |
| Next state known in advance | 816/816 | 170.28 |

The replay charges the recorded verifier time. For a hit it removes the full recorded wall time of the next draft. It assumes the ANE result is ready, accepts the same proposals and introduces zero extra latency or resource contention. One and four hypotheses can absorb mean additional wall costs of 0.40 and 0.97 ms per verifier cycle respectively before they lose their estimated benefit. Generating fifteen proposals on every cycle to make an extra full-prefix guess reached only 147.14 tok/s in a separate replay after charging the larger draft.

The native worker also ran the scaled Core ML graph alongside the real Metal verifier, using captured inputs to isolate hardware contention. The result was discarded. The paired timing table uses 105 positions with up to 128 cached tokens and excludes the first request, which loaded the graph. The early launch started after submitting the verifier. The late launch started after the existing Neural Engine context projection.

| Concurrent graph calls | Median ANE work, ms | Ready when the native verifier finished | Mean added elapsed ms, including any wait for the ANE |
|---|---:|---:|---:|
| One early | 3.86 | 105/105 | 0.62 |
| Four early | 14.43 | 105/105 | 2.64 |
| One late | 3.58 | 41/105 | 0.34 |

All 36 responses matched the control in each arm. Invoking one or four early graph calls exceeded the corresponding replay break-even cost on these measurements. The narrow late-launch margin excludes the work to assemble the hypothesized next state and score the returned shortlist.

An early launch would need a draft before the latest context projections are ready. A separate replay masked the four or eight most recent context rows while keeping the actual next anchor and its absolute RoPE position. On the 108 captures, the scaled Neural Engine graph accepted 427 proposals with the full context, 228 with four rows masked and 131 with eight rows masked. This replay kept the native top-16 candidate lists fixed and measured proposal acceptance before target verification.

### Overlapping draft context with target verification

During greedy DFlash2 verification, the GPU releases the five target taps after layer 36. The Neural Engine projects context keys and values from the full candidate batch while Metal finishes the last three layers and the full-vocabulary output projection. The verifier keeps only the committed context rows. The projection produced bit-identical prefixes across three captured inputs, using every verified width from two through eight.

| Matched native coding run | Before overlap | With overlap |
|---|---:|---:|
| All 36 tasks, wall decode tok/s | 159.8 | 162.3 |
| 12 held-out tasks, wall decode tok/s | 155.2 | 157.1 |
| All 36 tasks, GPU decode tok/s | 171.4 | 171.3 |
| All 36 tasks, decode seconds | 54.71 | 53.89 |
| Draft-context rows projected on the Neural Engine | 11,430 | 14,525 |
| Passing coding tasks | 25/36 | 25/36 |

Each task ran once in each configuration. All 36 responses matched in text, decoded length and finish reason. Projecting some rejected rows ahead of time increased Neural Engine work and shortened the critical path on this workload. The measured GPU rate was nearly unchanged.

After deployment, all four live coding replies matched the preceding release and passed their checks. The three fresh tasks pooled to 157.4 decode tok/s. The tokenizer edit reached 344.0 tok/s with prompt copying. A separate cold 23,559-token request ran both Neural Engine paths, prefilling at 1,009.5 tok/s. It produced the same passing 770-token answer at 145.6 decode tok/s.

### M5 attention during verification

Dense Q4 KV verification shares each 32-token key/value tile across four query positions and eight query heads. Eight partitions compute FP32 softmax statistics and weighted values, then a second kernel merges them and applies the gate. The engine selects this path for five to eight target rows from 512 cached tokens until sparse index selection takes over. The native test checks partially populated tiles, completely masked partitions and the merged result against scalar causal attention.

| Eight target rows | Previous attention + merge | MPP split-KV attention + merge |
|---|---:|---:|
| 512 cached tokens | 60.7 µs | 30.0 µs |
| 1,024 cached tokens | 104.5 µs | 46.0 µs |
| 2,048 cached tokens | 194.6 µs | 77.6 µs |

These are isolated GPU kernel timings. The maximum absolute output difference across these shapes was 0.00006. Verification also parallelizes the normalized MoE router across tokens. On eight rows the isolated routing step fell from 13.49 to 3.63 µs, with byte-identical output on the tested cases.

For long prompts, the QSA indexer now selects the highest-scoring key groups in parallel once all rows in the prefill tile require sparse attention. Eight query rows at 16,384 context tokens took 2.31 ms with the previous selector and 0.019 ms with the parallel selector. At 65,536 tokens, the same step took 4.63 ms and 0.127 ms. Every paired prefill measurement improved while the native worker shared the GPU. The timed region covered selection alone. GPU fixtures through 262,144 tokens matched a CPU reference for ties, signed zeros, NaNs and partial final groups. Single-row decode timing varied between runs.

A sparse verifier prototype builds a union of selected four-token key groups for every tile of four query rows. Each group carries a row mask. The matrix attention applies that mask and the per-row causal limit, including at the transition from dense to sparse selection. The GPU union matched a CPU set-and-order reference across the test cases. Across the synthetic fixtures, the maximum difference from the existing attention output was 0.000062. Sharing all eight query heads for one row in the scalar kernel produced bit-identical results and ran slower in the eight-row fixtures.

| Long synthetic context, eight verifier rows | Existing attention and merge | Shared selection, MPP attention and merge |
|---|---:|---:|
| 65,529 cached tokens, rows share all 512 selected groups | 225.6 µs | 109.6 µs |
| 65,529 cached tokens, rows share 70% of their groups | 224.2 µs | 172.8 µs |
| 65,529 cached tokens, each row selects independently | 225.2 µs | 305.7 µs |

On three native coding requests with 3,431, 13,242 and 23,559 prompt tokens, the median union for a full four-row tile contained 663, 866 and 899 groups respectively. Each row individually selects 512 complete groups and includes the current incomplete group when present.

Replaying 15 recorded selection lists with synthetic query and cache values reduced median GPU time from 261.5 to 183.9 µs. All 15 fixtures improved. The maximum output difference remained 0.000062.

| Native coding request | Prompt tokens | Existing decode tok/s | Shared-selection decode tok/s |
|---|---:|---:|---:|
| SQLite dense ranking | 3,431 | 155.0 | 153.4 |
| Python deduplication | 13,242 | 120.7 | 126.2 |
| Python interval merging | 23,559 | 146.8 | 153.8 |
| Pooled | | 138.7 | 143.8 |

Each task ran once per configuration and passed its executable check in both runs. All three responses changed in text and length. The prototype used shared selection on sparse verifier batches of seven or eight rows. Pi resumed its standard sparse attention path after the trial.

The serving implementation measures overlap on the GPU and picks a path per tile. It uses the shared matrix path for up to 1,152 distinct groups across four rows or 960 across three. Larger unions use the existing scalar verifier. The native check covers dense-to-sparse transitions, partial groups, and a batch where one tile shares keys while the other falls back. The maximum error on the shared tiles was 0.000008. Fallback output matched the scalar reference bit for bit. In a separate run on the 15 recorded selections, the guarded implementation improved 14 fixtures. A batch using both the shared and scalar paths took longer than the scalar reference.

| Native request | Cold prompt tokens | Before, decode tok/s | With overlap fallback, decode tok/s |
|---|---:|---:|---:|
| SQLite dense ranking | 3,431 | 143.9 | 152.8 |
| Python run-length encoding | 6,075 | 144.5 | 162.2 |
| Python topological ordering | 10,159 | 156.7 | 159.0 |
| Python deduplication | 13,242 | 121.4 | 120.5 |
| SQLite employee and manager join | 17,288 | 128.1 | 133.4 |
| Python interval merging | 23,559 | 146.8 | 151.2 |
| Pooled | | 142.3 | 145.9 |

All six cold requests passed in both configurations. Five responses changed. Total decode time fell from 11.97 to 10.22 seconds while decoded length fell from 1,703 to 1,492 tokens. On the longest candidate request, the Neural Engine processed 23,552 Engram rows and 2,799 draft-context rows.

The serving build passed 94 native checks and 40 Python tests. It measured 164.0 decode tok/s across 36 short-context coding tasks. All 36 responses matched the preceding release in text, token count and finish reason, with 25 passing their executable checks.

The scalar Q4 verifier also ran with one, four, eight, and sixteen split-KV partitions on the M5 Pro. The isolated GPU test used the existing attention and merge kernels. It covered query batches of two, four, and eight rows, with synthetic dense inputs and fifteen selection lists recorded from long native requests. The table reports the median paired time change against eight partitions across each group of fixtures.

| Context and input | Fixtures | One partition | Four partitions | Sixteen partitions |
|---|---:|---:|---:|---:|
| 64–256 cached tokens, synthetic | 9 | −7.2% | −16.4% | +69.3% |
| 512–2,040 cached tokens, synthetic | 9 | +42.2% | −2.2% | +19.5% |
| Long context, recorded sparse selection lists | 15 | +4.2% | −2.1% | +10.6% |

The four-partition variant changed 79 FP16 output values across the nine short fixtures. The largest absolute output difference across all variants was 0.000061. The production verifier keeps eight partitions.

#### Pairing logical attention splits for short contexts

For up to 128 cached and verification tokens, the scalar Q4 verifier now puts two logical partitions in one threadgroup and shares the query loads. Each partition keeps the same key range, score reduction, and weighted-value accumulation order. The Metal dispatch grid and reusable verifier commands stay the same. GPU tests compared every FP32 partial vector, maximum and softmax sum and every merged FP16 value at verifier widths two, three, four, seven and eight. They passed with empty splits and immediately below, at and above the 128-token boundary.

The isolated version that dispatched four physical threadgroups for the eight logical splits reduced median GPU time by 55.5% across 50 short-context fixtures, including the merge. Production uses the existing eight-group dispatch with four groups returning early on short contexts. The fast path was eligible on 418 of 1,970 verifier cycles in a captured coding run.

| Native 36-task coding comparison | Previous Q4 attention path | Paired short splits |
|---|---:|---:|
| Pooled wall decode tok/s | 169.00 | 169.89 |
| Passing tok/s | 134.11 | 134.82 |
| GPU decode tok/s | 179.05 | 178.82 |
| Held-out wall decode tok/s | 170.90 | 171.07 |
| Executable checks passed | 31/36 | 31/36 |

All 36 responses matched in text, token counts and finish reason. The median paired wall-clock gain was 0.43%, with a 95% task-bootstrap interval of 0.28% to 0.58% across one run per arm. The native verification suite passed all 95 checks.

After the request-boundary restart, the 23,559-token interval-merging prompt returned the same passing 637-token response at 140.66 decode tok/s. The worker recorded 23,552 Engram rows and 2,886 draft-context rows on the Neural Engine.

#### Sharing Q4 cache loads across query rows

An isolated Metal trial reused packed key and value loads for two adjacent query rows when both used the same split. The 128-thread group kept the existing eight logical partitions and produced bit-identical partial outputs, softmax metadata and merged FP16 outputs on all 50 fixtures. The timed region covered attention and merge. Starting context lengths ranged from zero to 120 tokens, with up to eight verifier rows.

| Verifier rows | Median paired GPU time reduction |
|---:|---:|
| 2 | −11.13% |
| 3 | 5.47% |
| 4 | 13.28% |
| 7 | 14.23% |
| 8 | 7.54% |
| All fixtures | 8.07% |

The first 128-thread version improved 37 of 50 fixtures. A variant sharing both query rows and partitions in the serving 256-thread grid took 28.24% longer by median. These are isolated timings from the first implementation.

The refined kernel keeps one set of packed keys and values in registers. The native verifier selects it when both rows of every pair use the same split boundaries, with at least three rows and at most 128 cached tokens. Each row still applies its own causal mask. Odd batches handle the last row in the same dispatch. The verifier records separate command buffers when the kernel or grid changes.

| Verifier rows | Refined median paired GPU time reduction |
|---:|---:|
| 2 | −11.31% |
| 3 | 3.78% |
| 4 | 14.17% |
| 5 | 19.42% |
| 6 | 16.26% |
| 7 | 16.86% |
| 8 | 10.99% |
| All 80 fixtures | 13.04% |

All 80 fixtures matched partial outputs, softmax metadata and merged FP16 outputs bit for bit. Across widths four through eight the refined kernel improved every eligible isolated fixture. The native numerical suite also exercised odd row counts, split boundaries and the transition to the longer-context path.

| Paired 36-task live run | Serving split path | Shared query-row loads |
|---|---:|---:|
| Pooled wall decode tok/s | 178.16 | 177.88 |
| Passing tok/s | 141.39 | 141.16 |
| Held-out wall decode tok/s | 175.69 | 175.15 |
| Executable coding checks passed | 31/36 | 31/36 |

All 36 replies matched exactly. The paired query path was eligible on 233 of 1,973 verifier cycles. The measured end-to-end rates were within 0.2% of each other.

After the restart, the cold 23,559-token coding prompt returned the same passing 637-token answer at 148.34 tok/s, with 23,552 Engram rows and 2,840 draft-context rows on the Neural Engine. The streamed verbatim-copy fixture also matched its original source.

The implemented kernel for 129–256 cached tokens reduced median attention-plus-merge time by 15.12%. It preserved the original eight-SIMD reduction order and matched every partial output, softmax entry and merged FP16 output bit for bit on 63 fixtures. It improved 53 fixtures.

| Verifier rows | Median paired GPU time reduction |
|---:|---:|
| 2 | −24.15% |
| 3 | 2.58% |
| 4 | 12.84% |
| 5 | 22.03% |
| 6 | 20.82% |
| 7 | 15.45% |
| 8 | 15.29% |
| All 63 fixtures | 15.12% |

The native verifier now uses the 129–256-token kernel where adjacent rows share split boundaries. Both context ranges reuse the same kernel source, with separate threadgroup layouts for their working sets. All attention layouts at a fixed width and state bank share the recorded layer-zero DeltaNet commands. The paired comparison changes only the cache range, with both arms sharing these commands.

| Paired 36-task live run | Sharing through 128 tokens | Sharing through 256 tokens |
|---|---:|---:|
| Pooled wall decode tok/s | 177.86 | 177.81 |
| Pooled GPU decode tok/s | 187.22 | 187.34 |
| Passing tok/s | 141.15 | 141.11 |
| Held-out wall decode tok/s | 175.56 | 175.60 |
| Executable coding checks passed | 31/36 | 31/36 |
| Held-out checks passed | 9/12 | 9/12 |

All 36 replies matched in text, token usage and finish reason. The additional path ran on 404 verifier cycles. The pooled wall-clock change was −0.03%, with a task-bootstrap 95% interval from −0.29% to +0.22%. This test resolved no end-to-end throughput difference.

After the request-boundary restart, the cold 23,559-token coding input yielded the identical passing 637-token reply at 144.97 decode tok/s. Engram projection processed 23,552 rows and draft-context projection processed 2,840 rows on the Neural Engine. The Pi endpoint streamed the expected `READY` response.

When the original query pairs would cross a partition boundary, the verifier now processes the first row alone and pairs the remaining rows. Each new pair starts at an odd causal key count, so the two rows use the same split length. An even-width batch dispatches one additional group to process its final row. The layout matched all partial and merged outputs on 68 crossing fixtures. Attention plus merge ran faster on 66 of them, with a 15.22% median reduction.

| Paired 36-task live run | Pairs anchored at the first row | Pairs shifted at split boundaries |
|---|---:|---:|
| Pooled wall decode tok/s | 177.73 | 177.92 |
| Pooled GPU decode tok/s | 187.27 | 187.50 |
| Passing tok/s | 141.04 | 141.19 |
| Held-out wall decode tok/s | 175.38 | 175.90 |
| Executable coding checks passed | 31/36 | 31/36 |
| Held-out checks passed | 9/12 | 9/12 |

All 36 replies matched in text, token usage and finish reason. The new layout ran on 379 of 1,973 verifier cycles. Pooled wall throughput rose by 0.11%, with a task-bootstrap 95% interval of −0.16% to +0.36%. The cold 23,559-token input after the request-boundary restart produced the same passing 637-token reply at 146.88 tok/s. The Neural Engine processed 23,552 Engram rows and 2,840 draft-context rows.

#### Specializing dense Q4 attention for the native head shape

The dense verifier now specializes the existing scalar kernel for 256-dimensional heads, the native eight-way split and up to 2,048 aligned Q4 cache rows. For contiguous causal attention, it uses the query row and key positions directly. The same FP32 score reductions, online softmax rescaling and final accumulation serve the specialized and general layouts.

| Starting context | Fixtures | Median paired GPU time reduction for attention and merge |
|---|---:|---:|
| 256–383 | 42 | 18.56% |
| 384–511 | 35 | 18.17% |
| 512–1,023 | 21 | 17.44% |
| 1,024–2,040 | 28 | 17.01% |
| All fixtures | 126 | 17.64% |

All 126 fixtures preserved the partial weighted values, softmax statistics and merged FP16 outputs bit for bit. A separate online prototype shared one packed tile across two query rows. It had the same exact outputs on 77 fixtures at starting lengths 256–504. With four heads per group it took 20.81% longer by median. With two heads per group it took 4.01% longer.

| Paired 36-task live run | General dense path | Specialized dense path |
|---|---:|---:|
| Pooled wall decode tok/s | 177.62 | 178.07 |
| Pooled GPU decode tok/s | 187.63 | 187.92 |
| Passing tok/s | 140.95 | 141.31 |
| Held-out wall decode tok/s | 175.33 | 176.03 |
| Executable coding checks passed | 31/36 | 31/36 |
| Held-out checks passed | 9/12 | 9/12 |

All 36 replies matched in text, token usage and finish reason. The specialization was eligible on 896 of 1,973 verifier cycles. The paired wall-throughput change was +0.26%, with a task-bootstrap 95% interval of -0.15% to +0.63%.

The request-boundary restart passed the cold 23,559-token check. The identical 637-token reply decoded at 146.39 tok/s. The Neural Engine processed 23,552 Engram rows and 2,840 draft-context rows.

#### Packing QSA projection activations

The M5 verifier transposes FP32 activations into contiguous SIMD lanes before projecting the query, key, value and indexer channels. It uses the same vector layout as the vocabulary projection and reuses the attention scratch after the hyperconnection mix. A SIMD group projects two channels. Separate scalar accumulators keep the low and high dot products in the original order. A four-channel prototype took 376.71 µs at eight rows and a two-channel variant with vector accumulators took 214.67 µs on layer 3.

With Kitani layers 3, 19 and 39 and two through eight verifier rows, the serving kernel matched all four raw FP32 output buffers bit for bit. All 21 fixtures ran faster, with a median paired GPU time reduction of 22.99% including the transpose. At eight rows the median fell from 142.75 to 107.00 µs. The native regression compares all four outputs before normalization and runs the packed eight-row result through Q4 KV attention and ring rollback.

| Paired 36-task live run | Row-major QSA projection | Packed QSA projection |
|---|---:|---:|
| Pooled wall decode tok/s | 177.86 | 179.78 |
| Pooled GPU decode tok/s | 191.87 | 193.66 |
| Passing tok/s | 141.15 | 142.67 |
| Held-out wall decode tok/s | 175.12 | 176.74 |
| Executable coding checks passed | 31/36 | 31/36 |
| Held-out checks passed | 9/12 | 9/12 |

All 36 replies matched in text, token usage and finish reason. Both arms followed the same 1,973 recorded verifier cycles, including proposal widths and accepted prefixes. Across 8,415 decoded tokens, wall decode time fell from 47.31 to 46.81 seconds. The paired throughput change was +1.08%, with a task-bootstrap 95% interval of +0.02% to +2.00%. The previous DeltaNet run reached 182.41 tok/s in a separate session.

After the request-boundary restart the 23,559-token cold request returned the identical passing 637-token reply at 150.95 tok/s. The Neural Engine processed 23,552 Engram rows and 2,840 draft-context rows. Pi streaming passed.

#### Specializing the attention output projection

All 30 DeltaNet and ten QSA layers project 4,096 FP16 inputs into 2,048 residual channels. A trial specialized the aligned Q4 projection for that shape and injected the result into all four FP32 streams. The next hyperconnection mix recomputes their squares in a fixed order, which let the two- and three-row cases omit the prior atomic updates.

An isolated Metal comparison used weights from DeltaNet layers 0, 14 and 38 and QSA layers 3, 19 and 39. Each fixture had six warm-up rounds and 19 timed rounds with rotating execution order. The 256-thread specialization produced identical FP32 residual streams and took less GPU time on all 42 fixtures. Median paired time fell by 13.84%. A separate trial transposed the FP16 input before this projection and increased median time by 2.33% relative to the specialized row-major kernel.

| Verifier rows | Previous projection, µs | Fixed shape, µs |
|---:|---:|---:|
| 2 | 24.13 | 19.19 |
| 3 | 27.69 | 21.29 |
| 4 | 23.94 | 20.54 |
| 5 | 27.67 | 23.77 |
| 6 | 31.27 | 27.38 |
| 7 | 35.63 | 31.92 |
| 8 | 39.65 | 35.83 |

Two 36-task live comparisons reversed which arm ran first on each task. Across 3,946 verifier cycles per arm, all outputs, accepted prefixes and finish reasons matched. Both arms passed the same 31 checks per round.

| Paired coding runs | Current projection | Fixed shape |
|---|---:|---:|
| First round wall tok/s | 176.07 | 175.19 |
| Reversed round wall tok/s | 160.73 | 160.36 |
| Pooled wall tok/s | 168.05 | 167.45 |
| Pooled GPU tok/s | 182.94 | 183.22 |
| Pooled passing tok/s | 133.36 | 132.88 |

The estimated change in wall throughput was −0.36%, with a 95% task-bootstrap interval of −1.81% to +0.94%. The release retained the previous attention output projection.

### Adaptive prompt verification and Pi

A new match in consistent-verifier mode now checks its first eight target rows through the regular native verifier. When the entire segment agrees, the next matching segment can use the wide prompt-copy path. In the ratio-normalization task, the previous flow committed a short prompt copy using prefill arithmetic. The relative RMS difference in the next target input to the language head was 11.06% across the two draft profiles. The first selected token differed 141 positions later.

The regression replay alternated the original and fitted drafts twice on the same prompt. With the new probe, all 222 committed rows matched bit for bit at the input to the target head, and all four runs selected the same tokens. Another check restored 11 fixed prefixes, used verifier widths from two to eight, and compared commits of one, two and four rows. The first two predictions and the tested DeltaNet, QSA and Engram committed state digests matched across widths.

After the request-boundary restart the 36-task suite passed the same 31 checks, including nine of twelve held-out checks. It measured 178.09 pooled decode tok/s and 141.33 passing tok/s. A separate verbatim-copy fixture returned the entire 969-token Python function at 578.77 decode tok/s, averaging 88.09 emitted tokens per verifier step. This run measured copying from the prompt.

The original probe first verified up to 32 rows at a new matching passage. When every proposal matched and the next passage continued at the same source and output positions, the verifier expanded to the configured width. The M5 GPU matrix units compute the output projection on wide batches, with a full-vocabulary argmax for every row. The tokenizer edit returned the same 564 decoded token IDs in a two-run matrix-head comparison with the prior projection.

A four-task run used Kitani with both Core ML projections, a 128-row Engram threshold, a 128-row prompt lookup limit, K=7 and draft confidence 0.4. Each task received one warm-up and three timed runs. The tokenizer edit measured 303.5, 301.3 and 300.0 decode tok/s. The fresh Python refactor, interval merger and SQL query measured 133.2, 133.9 and 138.9 tok/s respectively by median. All twelve responses passed. The pooled rate was 172.7 tok/s, compared with 170.2 for the prior 64-row profile. This run preceded the later Metal submission-boundary change. A separate byte-range parser task failed its executable checks on both builds. The generated implementation misread the `bytes=` prefix.

On a traced 48-token coding request, 80.6% of routed experts handled only one or two token positions in an eight-row verification batch. These small batches limit reuse of expert weights during fresh generation. Long copied passages can amortize the same target evaluation across many more accepted positions.

A subsequent native trace retained the expert IDs for all 40 layers on deduplication, interval merging, SQL ranking and the tokenizer edit. The mean number of distinct experts per layer was 12.4 at two verifier rows, 20.2 at four rows and 33.1 at eight rows. Across 221 adjacent verifier pairs, 47.1% of the next call's layer-and-expert pairs recurred from the preceding call. An optimistic expert-only LRU simulation still had zero hits at 512 MiB because each call traverses all layers. The full expert weights already reside in unified memory.

In that trace, two-row verification committed 1.55 tokens per call, compared with 6.75 when the confidence policy selected eight rows. Counting the dense weight pass and each distinct layer-and-expert weight once gives 2.02 GB and 3.15 GB per call respectively. Eight-row calls committed 2.8 times as many tokens per logical weight byte. These figures exclude KV, activations, rollback and the draft. The policy selected eight rows on higher-confidence positions, so the trace cannot predict acceptance if the same width is used everywhere.

Two exact gate/up scheduling variants shared activation loads or split batches by how many tokens selected the same expert. Neither consistently beat the current kernel across three real weight samples. A two-pass down projection reused packed expert weights and kept the existing reduction order. It matched every FP32 output bit in the kernel fixture and matched the live coding responses. The four-task comparison showed about 1% lower GPU decode throughput on the two-pass path across two rounds. Pi continues to use the fused down projection.

A later prototype sorted the expert routes once in the planner and passed that order to the down projection. On actual Kitani layer-zero weights at two rows, an isolated warmed sample went from 29.8 to 26.3 µs with bit-identical outputs. The native request comparison retained all 36 texts, decoded lengths and finish reasons. Pooled decode changed from 159.8 to 160.5 tok/s across one pass through the 36-task suite. The held-out rate was 155.2 versus 155.0 tok/s. The serving build keeps the existing order calculation.

#### Sharing routed weights across verifier row pairs

The fused Q3 down projection now shares packed expert weights between two adjacent verifier rows at batch widths four, six, and eight. Each threadgroup filters the existing sorted expert list to the current pair. The kernel preserves each row's ordered FP32 sums and fuses the hyperconnection injection. The regression also falls through the half-block arithmetic used when a row has missing routes and checks the resulting streams bit for bit.

On 36 isolated fixtures using real Kitani weights and recorded route selections from layers 0, 9, and 21, the paired kernel was faster in every fixture. The median paired GPU time reduction was 6.7%, with byte-identical stream outputs. The replay used synthetic intermediate activations. In the original capture eligible rows shared a mean 3.19 of their eight routed experts with their paired row.

| Native coding comparison | Existing Q3 down projection | Paired weight reads |
|---|---:|---:|
| All 36 tasks, pooled wall decode tok/s | 169.12 | 170.83 |
| Passing tok/s | 134.21 | 135.57 |
| Pooled GPU decode tok/s | 179.36 | 179.30 |
| Held-out wall decode tok/s | 170.85 | 172.17 |
| Executable checks passed | 31/36 | 31/36 |

All 36 responses matched in text, token counts, and finish reason. The median paired wall-clock increase was 1.03%, with a 95% task-bootstrap interval of 0.66% to 1.33% across one run per arm. The native verification suite passed all 96 checks.

After deployment, the cold 23,559-token interval-merging request returned the same passing 637-token response as the previous build. It decoded at 143.40 tok/s, with 23,552 Engram rows and 2,886 draft-context rows processed on the Neural Engine.

#### Time by native verifier stage

The Kitani profile at `10895d6` recorded Metal 4 GPU timestamps inside the reusable target batches. The run captured 408 verifier cycles across 35 synthetic coding tasks, sampling absolute token offsets with remainder zero or one modulo eleven. Each cycle includes layer zero, layers 1–36, and the final three layers plus the full-vocabulary head. All 36 coding responses matched the uninstrumented worker in text, decoded length and finish reason. The short request without a sampled offset contributed to that response check.

| Target rows | Cycles | Target GPU ms | Hyperconnections and taps | DeltaNet input | QSA | MoE gate/up | MoE down | Full-vocabulary head |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 57 | 15.67 | 2.69 | 2.58 | 1.28 | 2.73 | 1.98 | 1.32 |
| 4 | 43 | 20.41 | 3.33 | 3.17 | 1.74 | 4.03 | 2.80 | 2.13 |
| 6 | 46 | 25.08 | 3.75 | 4.09 | 2.12 | 5.59 | 3.74 | 2.23 |
| 8 | 145 | 28.76 | 4.80 | 3.42 | 2.66 | 7.01 | 4.68 | 2.23 |

All timings are independent medians in milliseconds. The total also includes Engram, MoE routing, DeltaNet recurrence and DeltaNet output. The diagnostic splits indirect command ranges at timestamps, so production timings come from the uninstrumented suite. The eight-row MoE gate/up and down intervals account for about 41% of total target GPU time. The DeltaNet input interval falls from six to eight rows where the serving matrix projection is enabled. [Metal 4 compute timestamps](https://developer.apple.com/documentation/metal/mtl4computecommandencoder/writetimestamp%28granularity%3Acounterheap%3Aindex%3A%29)

| Native A/B on 36 coding tasks | Serving control | Packed HC at 3–5 rows and wider MoE down threadgroups | Matrix DeltaNet at 5–8 rows | GPU-sized MoE gate/up grid |
|---|---:|---:|---:|---:|
| Wall decode tok/s | 164.0 | 164.4 | 159.6 | 164.4 |
| Passing decode tok/s including time spent on failures | 96.2 | 96.4 | 86.4 | 96.4 |
| Executable checks | 25/36 | 25/36 | 24/36 | 25/36 |
| Responses that differed from the control | | 0/36 | 27/36 | 0/36 |

For the packed trial, the three- to five-row hyperconnection benchmark used six Kitani layers. Stream squares, low-rank values, injection gates and mixed vectors matched bit for bit. Median GPU time at four rows fell from 128.37 to 117.88 µs across the normalization and two projections. The native trial used 256 threads per group for the routed down projection, up from 64. The full-suite timing gain was 0.24%, with 28 of 36 matched requests running faster.

The matrix trial extended the existing SIMD-group projection and convolution from widths seven and eight to widths five through eight. At six rows with real layer-zero weights and synthetic activations, its isolated GPU time fell from 354.17 to 298.87 µs. Convolution backups matched byte for byte and the maximum raw FP16 QKV difference was 0.00195. All 94 native checks passed, including projection and partial rollback at widths five through eight. Pi uses the matrix projection at widths seven and eight.

The GPU-sized grid used the router's existing count of distinct experts to launch only the selected experts and the shared expert. A Metal 4 indirect grid dispatch replaced the fixed-grid indirect command buffer range for each gate/up call. All texts, decoded lengths and finish reasons matched the serving control. The full-suite timing gain was 0.26%, with 31 of 36 matched requests running faster. Pi resumed the fixed-grid profile after the diagnostic. [Metal 4 indirect grid dispatch](https://developer.apple.com/documentation/metal/mtl4computecommandencoder/dispatchthreadgroups%28indirectbuffer%3Athreadsperthreadgroup%3A%29)

#### Parallel hyperconnection mixing

The up projection mixes four residual streams. In each group of eight SIMD lanes, the dot-product reduction already makes each gate value available to every lane. The kernel at `788d3a2` assigns one verifier row to each lane for normalization, sigmoid gating and the final four-stream reduction. The order of the floating-point sums and the checkpoint weights stay the same.

The isolated test used captured activations and Kitani layers 0, 7, 18, 28, 34 and 39, with and without injection. It timed the complete normalization, down projection and up projection. Each fixture used three warmups and ten measurements per implementation with alternating order. Low-rank values, injection gates, mixed vectors and the next square buffer matched bit for bit.

| Rows | Serial median µs | Parallel median µs | Faster fixtures |
|---|---:|---:|---:|
| 1 | 18.90 | 19.23 | 0/12 |
| 2 | 22.15 | 21.82 | 11/12 |
| 3 | 25.22 | 23.53 | 12/12 |
| 4 | 28.61 | 26.43 | 12/12 |
| 5 | 34.35 | 31.70 | 12/12 |
| 6 | 32.98 | 29.96 | 12/12 |
| 7 | 37.74 | 34.22 | 12/12 |
| 8 | 45.67 | 41.95 | 12/12 |

For verifier widths two through eight, 83 of 84 fixtures improved with a median paired time reduction of 7.71%. The one-row batched control was slightly faster. Ordinary one-token decode uses a separate kernel. A native regression compares batches of two through sixteen against independent rows and checks the output boundaries.

| Paired 36-task live run | Serial mixer rows | Parallel mixer rows |
|---|---:|---:|
| Pooled wall decode tok/s | 172.21 | 175.15 |
| Pooled GPU decode tok/s | 189.27 | 191.36 |
| Passing tok/s | 136.67 | 138.99 |
| Held-out wall decode tok/s | 171.15 | 174.55 |
| Executable coding checks passed | 31/36 | 31/36 |
| Held-out checks passed | 9/12 | 9/12 |

The native worker alternated execution order across tasks. Both arms generated 8,415 tokens and matched in text, usage, finish reason and pass status. Positions, widths and accepted counts matched across all 1,973 verifier cycles. Decode time fell from 48.86 to 48.05 seconds. The wall rate rose **1.70%** with a paired task-bootstrap 95% interval of +0.54% to +2.92% over 10,000 resamples.

The uninstrumented runs below took place in separate sessions. All 36 replies matched the earlier 182.41 tok/s DeltaNet run. The [per-task measurements](reference/mixer-63d6486.csv) include the serial and parallel arms of the mixer comparison and the deployed worker at `63d6486`.

| Native worker | Decode seconds | Wall tok/s | GPU tok/s | Passing tok/s | Held-out wall tok/s | Cold 23,559-token check tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Parallel mixer at `788d3a2` | 53.16 | 158.30 | 173.99 | 125.62 | 161.79 | 146.38 |
| Parallel mixer with strided Neural Engine output at `63d6486` | 49.69 | 169.35 | 190.50 | 134.39 | 170.21 | 145.99 |

#### Hyperconnection stores and loop unrolling

A follow-up isolated the complete normalization, down and up sequence at `aafb392`. The [three rounds](reference/hc-store-unroll.csv) used six Kitani layers (0, 7, 18, 28, 34 and 39), both injection settings and five verifier widths. Each row reports the median of ten GPU calls after three warmups per configuration. The order rotated between calls. The three variants each change one aspect of the control. All four paths matched on the normalization values consumed by the mixer, low-rank activations, injection outputs and mixed vectors.

The first variant omits clearing the buffer for the next reduction. At six to eight rows it also omits storing a second copy of the sum of squares when packing the normalized inputs. The verifier already recomputes that value. The two other variants fully unroll the four-word Q4 decode loop in just one projection each. Times below are for the complete mixer. Percentages are medians of changes against the matching control. Negative values mean less GPU time.

| Rows | Control µs | Omit stores | Unroll down | Unroll up |
|---:|---:|---:|---:|---:|
| 4 | 80.03 | −0.27% | +6.82% | +0.86% |
| 5 | 32.89 | −0.80% | +8.44% | +7.37% |
| 6 | 31.44 | −0.57% | +10.14% | +5.14% |
| 7 | 36.22 | −0.69% | +13.75% | +2.95% |
| 8 | 43.79 | −0.67% | +2.65% | +5.52% |

The four-row control varied from 27.15 to 102.39 µs across rounds. Treat its absolute timing with caution. At widths five through eight neither unrolled variant won any of 144 comparisons. Omitting stores won 123 of 144. Even applying the eight-row median difference of 0.29 µs to all 81 mixers would save only about 0.023 ms per cycle. That estimate excludes scheduling effects and is not a measured decoding gain. The release keeps both loops and the current buffer contract. Any change to square writes must preserve narrower verifier batches and the separate MTP path.

#### Q3 expert gate/up projection layouts

An isolated Metal benchmark used real Kitani weights from layers 0, 9 and 21 and eight activations captured from the synthetic coding suite. It tested 45 combinations of layer, verifier width and routing pool. The route fixture chose eight distinct experts per token from pools of 12, 24 or 64. The timings are medians of warmed measurements. Each cell pairs a candidate with the control measured in the same run.

| Eight verifier rows | 12-expert pool, control / trial µs | 24-expert pool, control / trial µs | 64-expert pool, control / trial µs |
|---|---:|---:|---:|
| FP32 SIMD matrix | 131.0 / 132.2 | 146.1 / 196.9 | 168.6 / 291.5 |
| Grouped MPP with FP16 activation input | 132.4 / 141.1 | 147.0 / 258.1 | 170.3 / 404.9 |
| Original Q3 codes with separated affine values and payload word planes | 135.2 / 132.4 | 147.5 / 144.5 | 174.0 / 167.8 |

The FP32 matrix changes the summation order while retaining the same half-precision decoded weights. It agreed on 99.54% of the 995,328 FP16 routed outputs. The grouped MPP trial reused the prefill kernel's matrix path at every routed row count. It was slower on all 45 fixtures, with worst relative RMS difference of 0.00042. It excludes the cost of gathering and scattering rows. The two custom MPP tiles that staged FP32 activations as one or two FP16 fragments failed the numerical check. [Metal Performance Primitives programming guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf)

Both lossless layouts matched all 995,328 values and used the original byte count per expert. The layout with separate payload word planes improved 43 of 45 fixtures, with a 2.27% median paired kernel speedup. Testing 128 or 512 threads per group, or processing two output tiles per group, yielded no consistent improvement. A separate FP32 two-accumulator prototype was 1.1% slower by median and changed 767 routed outputs.

A read-only test traversed every packed Q3 word for the routed experts and reduced a checksum on the GPU. At eight rows with the 24-expert pool it took a median 47.3 µs, compared with 145.0 µs for gated projection. With the 64-expert pool those times were 120.6 and 172.2 µs respectively. The repeated single-layer reads can benefit from cache residency. Pi retained the original weight layout.

#### Parallel Q3 expert activation and scatter

In the interleaved Kitani layout the gate and up projections use 2,048 input channels, 512 output channels and eight routed experts per token. Once both dot products are reduced, every SIMD lane has the results. For batches of two through six rows, the new kernel assigns one lane to each token that uses the expert. Each active lane applies SwiGLU and writes the correct token and expert slot. The Q3 codes, affine values, dot-product order and routing policy are unchanged.

The isolated test replayed 84 captured routing plans on Kitani layers 0, 9 and 21. Each fixture compared the complete FP16 intermediate buffer and shared coefficients byte for byte. The benchmark randomized execution order, warmed both kernels six times and used the median of 25 timed calls per kernel. All 84 results matched. The specialization reduced median paired GPU time by 3.30% on widths two through six. It slowed the wider group by 0.11%, so widths seven and eight retain the general kernel.

| Verifier rows | Faster fixtures | Median paired GPU time reduction |
|---|---:|---:|
| 2 | 12/12 | 3.05% |
| 3 | 11/12 | 2.89% |
| 4 | 12/12 | 3.46% |
| 5 | 12/12 | 4.13% |
| 6 | 12/12 | 3.93% |
| 7 | 6/12 | −0.91% |
| 8 | 6/12 | −0.09% |

Two paired rounds ran the 36 fresh coding tasks at temperature zero with reasoning disabled and a 768-token cap. Each pair ran in the same native worker. The second round reversed the order within every pair. Both configurations used the parallel mixer and strided Neural Engine output. The specialization applied to 1,221 of 1,973 cycles per candidate round.

| Native coding comparison | General kernel | Specialized at 2–6 rows |
|---|---:|---:|
| First round, wall decode tok/s | 171.59 | 173.84 |
| Second round, wall decode tok/s | 174.08 | 175.24 |
| Pooled wall decode tok/s | 172.83 | 174.54 |
| Pooled GPU decode tok/s | 186.85 | 188.82 |
| Passing tok/s | 137.15 | 138.51 |
| Held-out wall decode tok/s | 167.67 | 170.31 |
| Executable checks in each round | 31/36 | 31/36 |
| Held-out checks in each round | 9/12 | 9/12 |

All 72 pairs matched in reply text, token usage, finish reason and check outcome. Positions, widths and accepted proposal counts matched across 3,946 paired cycles. Each arm generated 16,830 tokens. Native decode took 97.38 seconds with the general kernel and 96.42 seconds with specialization. GPU time fell from 90.07 to 89.13 seconds. The pooled wall rate rose **0.99%** and the GPU rate rose **1.05%**. Resampling the 36 tasks 10,000 times with both rounds kept together gave 95% intervals of +0.26% to +1.73% for wall rate and +0.54% to +1.59% for GPU rate.

The [per-task results](reference/experts-17758c6.csv) include wall decode milliseconds and GPU token rates for both paired rounds and a separate uninstrumented release run. Each row has a shared SHA-256 hash of the UTF-8 reply.

The deployed worker at `17758c6` generated 8,415 tokens in 46.72 seconds without diagnostic instrumentation. It matched all 36 replies and used the Neural Engine for 12,837 draft-context rows. The cold 23,559-token request decoded the same passing 637-token answer at 147.21 tok/s. The Neural Engine handled 23,552 Engram rows and 2,840 draft-context rows. Pi streaming passed.

| Release run | All 36 tasks | Held-out 12 tasks |
|---|---:|---:|
| Wall decode tok/s | 180.12 | 179.17 |
| GPU decode tok/s | 195.92 | 193.49 |
| Passing tok/s | 142.94 | 125.66 |
| Executable checks | 31/36 | 9/12 |

#### Reusing Q3 input sums across expert output channels

The [candidate at `1ed86f5`](https://github.com/mhudecheck/qwen4_a3b_mac/commit/1ed86f513730e053b1033f0d15114fd0fea54e20) computes the affine input sum for each routed 64-element block once per verifier row. Each of the 2,048 output channels can then read the sum. The kernel uses 64 FP32 values per row in the router logits buffer after routing finishes. The code preserves the existing addition order. Incomplete routes retain the half-block reduction.

The [84 routing fixtures](reference/q3-down-sums.csv) used recorded expert IDs for Kitani layers 0, 9 and 21, the model's original weights, and fixed synthetic activations and routing coefficients. Each trial compared all FP32 output streams with the single-row kernel byte for byte. All 84 matched. Each variant ran six warmups followed by 19 timed calls per fixture, with shuffled dispatch order after the first round. Times include the sum dispatch and buffer barrier where applicable. The reference is the shipped paired kernel for widths four, six and eight, and the single-row kernel for the remaining widths.

| Verifier rows | Reference median µs | Paired with sums, median µs | Median per-fixture time reduction | Faster fixtures |
|---:|---:|---:|---:|---:|
| 2 | 29.69 | 27.79 | 6.56% | 12/12 |
| 3 | 41.27 | 45.00 | −9.11% | 0/12 |
| 4 | 50.14 | 45.71 | 9.09% | 10/12 |
| 5 | 64.54 | 54.88 | 14.98% | 12/12 |
| 6 | 69.94 | 62.66 | 10.59% | 10/12 |
| 7 | 88.44 | 74.34 | 15.85% | 12/12 |
| 8 | 92.29 | 81.40 | 11.69% | 12/12 |

Three-row batches stay on the single-row kernel. At the selected widths, 68 of 72 fixtures ran faster and the median paired reduction was 10.83%. The table measures only the expert down projection. Its percentage column is the median of the paired time reductions across the 12 fixtures at each width.

An instrumented worker containing both implementations passed all 99 seed-1 native checks. The expanded regression covers widths two through eight, missing experts, empty rows and writes beyond the final live row. During a partial live comparison, the first 11 complete Python pairs matched on text, usage, finish, verdict and 916 verifier cycles. Ten tasks passed on both kernels. Other Pi requests were active, so the partial run supplies no release throughput estimate. The subsequent complete comparison below includes all three languages.

#### Routing and input reuse at `717ed57`

The release uses the native interleaved gate/up kernel at widths two through eight. It computes one FP32 affine input sum per 64 activations and shares it across 2,048 down-projection outputs at widths two and four through eight. With three rows the second pair would be half empty. Keeping the single-row down projection there was faster. The sums reuse the router logits buffer after route selection. Four seeds passed the exact tests for every sharing count, partially filled rows, empty routes and padded dispatches.

**How much does reading each weight once help?** The [84 routing fixtures](reference/q3-expert-routes.csv) replayed the same top-eight expert IDs on Kitani layers 0, 9 and 21. In the all-row prototype, eight lanes load a full block using a packed four-word load and a packed three-word load. Each lane unpacks its 64 centered codes once, then visits the active rows by clearing one mask bit at a time. Two accumulators per row preserve the parity of the ordered FP32 reduction. This measures valid, complete routes. The prototype never writes stream squares.

| Rows | Mean unique experts | Mean expert visits in pairs | Prior down µs | All rows, 128 threads µs | Paired with sums µs | Selected down path |
|---:|---:|---:|---:|---:|---:|---|
| 2 | 13.25 | 13.25 | 29.46 | 30.00 | 27.62 | Paired with sums |
| 3 | 17.75 | 21.33 | 41.12 | 40.39 | 44.69 | Single row |
| 4 | 22.67 | 27.50 | 50.91 | 51.55 | 45.21 | Paired with sums |
| 5 | 26.58 | 35.25 | 64.35 | 61.56 | 54.34 | Paired with sums |
| 6 | 29.67 | 40.92 | 71.06 | 73.48 | 63.38 | Paired with sums |
| 7 | 34.25 | 48.92 | 88.81 | 91.84 | 76.16 | Paired with sums |
| 8 | 37.17 | 54.42 | 92.85 | 92.11 | 82.29 | Paired with sums |

Down timings are medians across 12 fixtures per width, each with six warmups and 19 measured calls. The control used row pairs at widths four, six and eight. Both sum variants include the extra launch and buffer barrier. The 64-thread and 128-thread all-row variants matched every FP32 output byte. The eight-row logical visit count fell 32% from 54.42 to 37.17, but total projection latency changed by less than 1%. Branching across masks and keeping more row accumulators live can offset saved loads. These timings cannot establish the physical DRAM read count or isolate the limiting resource. The three-row gain was 0.73 µs on complete routes, too small to justify adding a separate incomplete-route implementation.

**Gate and up projection.** A four-row loader read two adjacent gate/up pairs and shared the hidden input across both pairs. Neighboring lanes exchanged half-blocks to keep the original order of the FP32 products. The benchmark used four warmups and 13 shuffled calls per variant. All 84 outputs and shared coefficients matched byte for byte. At eight rows, 83.2% of experts served one or two tokens. Specializing both counts took 261.52 µs against 170.65 µs for the general kernel. Restricting it to just one or two tokens took 235.02 and 214.75 µs respectively. A half-block variant took 214.73 µs. The four-row versions stayed out of the release.

The existing native path splits activation and scatter work across lanes. In [three additional rounds](reference/q3-gate-wide.csv), each fixture used eight warmups and 31 timed calls per implementation. All output bytes agreed. Each round used the same 24 route sets, so the 72 comparisons represent repeated measurements.

| Rows | General median µs | Native median µs | Median paired time reduction | Native faster |
|---:|---:|---:|---:|---:|
| 7 | 150.69 | 147.63 | 1.21% | 28/36 |
| 8 | 169.88 | 168.98 | 1.27% | 31/36 |

**Controlled coding comparison.** Two rounds alternated the order within task pairs, then reversed it. Only the down-projection dispatch and sum reuse changed between arms. Both arms kept the earlier gate/up cutoff of six rows. All 72 pairs matched in text, length, finish reason, verdict and verifier decisions across 3,946 cycles per arm. Each round used the new down path for 1,737 of 1,973 cycles. All runs used fresh coding prompts at temperature zero, reasoning disabled and a cap of 768 tokens.

| Metric | Previous down path | Paired with sums |
|---|---:|---:|
| First round wall tok/s | 178.23 | 179.62 |
| Second round wall tok/s | 174.34 | 174.65 |
| Pooled wall tok/s | 176.27 | 177.10 |
| Pooled GPU tok/s | 188.93 | 189.94 |
| Passing tok/s | 139.88 | 140.55 |
| Held-out wall tok/s | 172.27 | 174.28 |
| Executable checks per round | 31/36 | 31/36 |
| Held-out checks per round | 9/12 | 9/12 |

For 16,830 tokens per arm, wall decode fell from 95.48 to 95.03 seconds. Resampling 36 tasks 10,000 times with both rounds kept together gave a wall speed change of **+0.47%** with a 95% interval of **−0.25% to +1.35%**. The GPU speed change was **+0.54%** with an interval of **+0.08% to +1.13%**. The wall interval includes zero. This small full-workload change puts the isolated kernel gains in perspective.

**Deployed release.** The [per-task table](reference/experts-717ed57.csv) adds an uninstrumented run after the engine split, the paired sums change and the wider gate/up cutoff. It reproduced all 36 prior replies and generated 8,415 tokens in 46.99 seconds. Only the paired columns isolate the down-projection change.

| Release workload | Passed | Wall tok/s | GPU tok/s | Passing tok/s |
|---|---:|---:|---:|---:|
| All coding tasks | 31/36 | 179.08 | 193.18 | 142.12 |
| Held-out tasks | 9/12 | 175.27 | 189.67 | 122.93 |
| Python | 11/12 | 169.26 | 181.26 | 136.14 |
| JavaScript | 12/12 | 199.79 | 215.71 | 199.79 |
| SQLite | 8/12 | 169.14 | 184.99 | 70.46 |

The cold coding request processed all 23,559 input tokens from scratch. It processed 819.31 prompt tokens/s, then returned the same passing 637-token answer at 146.41 decode tok/s. The Neural Engine handled 23,552 Engram rows and 2,840 draft-context rows.

#### Replaying Metal commands during speculative decoding

These are separate comparisons against `717ed57`. The control recorded a fresh command batch for each step. In each experiment the same worker alternated arms within 36 pairs and reversed the order on the second pass. Temperature was zero, reasoning was off, contexts were fresh and the cap was 768 tokens. The two rounds repeat the same problems. Each arm produced 8,415 tokens in 1,973 verifier cycles per round, with 31/36 passing and 9/12 on the held-out split. We matched the answer hashes, lengths, finish reasons, verdicts and speculative decisions. Instrumentation ran only for the benchmark requests.

The CSVs split elapsed stage time by position in the candidate's cache history. `ordinary_first_us` measures the corresponding control steps when the candidate had to record a batch. `ordinary_warm_us` measures the control steps when the candidate could replay one. Each row sums those times for one task. The wall rates use all emitted tokens divided by total decode time. The 95% intervals resample 36 tasks 10,000 times with both rounds and arms kept together.

**Rollback.** [The experimental implementation](https://github.com/mhudecheck/qwen4_a3b_mac/tree/perf/rollback-replay) uses four reusable batches per plan. Two state banks each need separate commands for histories shorter than three tokens and for longer histories. Width and absolute position change in shared memory. The combined MTP synchronization path keeps its original encoding. A native fixture checked the convolution and recurrent state of all 30 DeltaNet layers, ten QSA rings and the Engram history after changes to width, bank and position. All 102 checks passed on seed 1.

| [Rollback comparison](reference/rollback-replay.csv) | One shot | Replay enabled |
|---|---:|---:|
| First uses, 272 steps | 201.12 ms | 226.37 ms |
| Warm uses, 1,318 steps | 979.27 ms | 953.15 ms |
| Round 1 wall tok/s | 181.33 | 180.83 |
| Round 2 wall tok/s | 164.14 | 163.81 |
| Pooled wall tok/s | 172.31 | 171.90 |
| Pooled GPU tok/s | 183.45 | 183.00 |

The cache served 82.9% of the 1,590 rollbacks. The 26.12 ms saved on warm calls barely covered the 25.25 ms first-use cost. Pooled wall throughput changed by −0.24% (95% interval −1.10% to +0.55%). Both rounds were slightly slower with replay. The release keeps one-shot rollback.

**DFlash2.** The release caches a Metal command batch for the five draft layers and top-16 selection. Each sequence plan owns up to 34 lazily allocated slots. Separate slots cover split and unsplit attention, zero to eight Metal context rows and one to eight rows of Neural Engine projection stride. A 128-byte shared state buffer supplies four sets of positions and live lengths. Recording again is necessary if the draft length, vocabulary screening mode or active shortlist size changes. Growing the underlying shortlist releases the old commands before rebinding the buffer.

A stride of eight can hold a committed prefix of just one row. Launching for the full stride keeps the buffer offsets fixed across replays. The shader rejects inactive rows before reading or storing them. The verifier checks the first rejected position and compares normalized hidden states, projected activations, top-16 values and IDs byte for byte against fresh encoding. The test changes positions across the attention split and sliding-window wrap, varies the shortlist and covers both Q4 and FP16 caches.

| [DFlash2 comparison](reference/draft-replay.csv) | One shot | Replay enabled |
|---|---:|---:|
| First uses, 838 steps | 2,426.00 ms | 2,516.79 ms |
| Warm uses, 3,104 steps | 8,710.38 ms | 8,399.66 ms |
| Round 1 wall tok/s | 174.67 | 176.09 |
| Round 2 wall tok/s | 171.52 | 172.07 |
| Pooled wall tok/s | 173.08 | 174.06 |
| Pooled GPU tok/s | 185.78 | 186.11 |
| Pooled passing tok/s | 137.35 | 138.13 |
| Held-out wall tok/s | 169.26 | 170.38 |

Four cycles across the two rounds used full prompt proposals and needed no draft. The other 3,942 steps reused commands 78.7% of the time. Warm steps saved 310.72 ms, with 90.79 ms spent on additional setup. Measured draft time fell by 219.93 ms. Overall decode time fell by 548 ms across 16,830 tokens. The draft timer includes command preparation and completion. It cannot explain the whole end-to-end difference. Wall throughput rose **0.57%** (95% interval +0.12% to +0.97%). GPU throughput changed by +0.18% (−0.08% to +0.45%).

**Standard worker at `aafb392`.** Both runs used the installed adapter on port 8080 and the native engine without timing instrumentation for individual draft steps. The worker stayed loaded between runs. Each run started fresh task contexts. Both matched all 36 control replies and all five failure cases.

| Run | Executable checks | Held out | Decode s | GPU s | Wall tok/s | GPU tok/s | Passing tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| [First](reference/draft-aafb392.csv) | 31/36 | 9/12 | 49.90 | 46.78 | 168.63 | 179.88 | 133.82 |
| [Repeat](reference/draft-aafb392-repeat.csv) | 31/36 | 9/12 | 47.93 | 44.59 | 175.58 | 188.70 | 139.34 |
| Pooled | 62/72 | 18/24 | 97.83 | 91.37 | 172.04 | 184.19 | 136.52 |

The repeat used 2.19 seconds less GPU time and 0.21 seconds more outside measured GPU work. The change between two runs of the same binary was larger than the gain from caching commands. A cold 23,559-token request also reproduced the passing 637-token solution at 970.69 prefill and 139.79 decode tok/s. The Neural Engine handled 23,552 Engram rows and 2,840 draft-context rows. [Recompute the paired and release results](../tools/coding_suite/README.md#audit-a-published-run)

#### Selective fast math and FP32 matrix projections

The [experiment branch](https://github.com/mhudecheck/qwen4_a3b_mac/blob/8375b5a/docs/PROJECTION_TRIALS.md) provides separate flags for these two changes. Neither is enabled in the Pi release. Both reduced GPU time per verifier cycle slightly. Both also changed answers, increased the number of cycles needed and failed the coding gate.

Each trial used a separate 36-task comparison on the same M5 Pro. A diagnostic worker alternated order within task pairs and selected the trial only for matching benchmark requests. It cleared cached verifier and draft commands before either arm to avoid replaying commands recorded for the other arithmetic. Both controls matched all 36 prior answers at `aafb392`. Temperature was zero, contexts were fresh, reasoning was off and the output limit was 768 tokens. Each table records the actual lengths and hashes for that arm. The task count is small and there is only one round per experiment.

| Native run | Wall tok/s | GPU tok/s | Passing tok/s | Passed | Held out | Tokens | Cycles | Tokens/cycle | Eight-row verifier GPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Fast math control](reference/selective-math-control.csv) | 181.14 | 194.52 | 143.75 | 31/36 | 9/12 | 8,415 | 1,973 | 4.265 | 25.44 |
| [Nine fast kernels](reference/selective-math-trial.csv) | 174.24 | 187.66 | 125.08 | 28/36 | 9/12 | 8,447 | 2,069 | 4.083 | 25.38 |
| [QSA control](reference/qsa-fp32-control.csv) | 173.54 | 190.46 | 137.72 | 31/36 | 9/12 | 8,415 | 1,973 | 4.265 | 25.95 |
| [FP32 matrix QSA](reference/qsa-fp32-trial.csv) | 172.74 | 187.53 | 82.55 | 23/36 | 5/12 | 8,542 | 2,053 | 4.161 | 25.50 |

The last column divides the sum of `m8_verify_gpu_ns` by the sum of `m8_cycles` and converts to milliseconds. It includes rollback when needed and excludes draft work. The width distribution and rejection positions changed with the answers. The stage differences therefore include changes in workload. The complete coding results determine release eligibility.

**Selective fast math.** [The compiler](../src/metal4_runtime.mm) accepts a subset of the requested entry points. It compiles an additional library only where the source exports a selected kernel. All other entry points use the original library, including those from the same file. [The device regression](../tests/metal_compile.cpp) dispatches two neighboring functions and reads the compiler's math mode from each. It also checks conflicting options, duplicate names, invalid selections and recovery. Standard serving and verification use safe math and precise functions.

An initial broad selection failed six native tests on seed 1. The failures covered hyperconnections, DeltaNet state, Q3 gate/up, Q3 down and two QSA paths. The narrower selection enabled both DeltaNet verifier input projections plus DFlash2 RMS normalization, Q4 linear and gated MLP projections, dynamic convolution and three attention kernels. Ranking and token selection stayed precise. All four seeds passed 101/101 native checks. In live coding, 29 replies changed. Four tasks regressed and one recovered. The JavaScript score fell from 12/12 to 9/12. The average eight-row draft GPU time was 2.165 ms on the control and 2.164 ms on the trial. The earlier isolated projection measurements do not predict a comparable whole-engine speedup.

**FP32 QSA.** The earlier matrix prototype kept its activations and accumulator in FP32 but rounded the adjusted Q4 bias and reconstructed weights to FP16. The deployed packed projection performs both operations in FP32. The new matrix kernel preserves that precision while computing eight output channels across eight token positions. Unused input columns repeat the last live row and have no output stores. The order of addition still differs.

The [isolated experiment](reference/qsa-matrix-precision.csv) compared layers 3, 19 and 39 on the real checkpoint at widths two through eight. Each median includes the input packing needed by its path. Each variant ran nine warmups and 27 timed calls in rotating order. Weight repacking ran before timing. All four projection buffers contribute to each fixture's error. Across 21 fixtures, the largest absolute difference from the deployed projection fell from 0.00015541 to 0.00000501. The median relative L2 error fell from 0.00000826 to 0.00000079. Repacking the FP32 variant's operands gave byte-identical results to the unpacked matrix path.

| Rows | Deployed packed µs | Matrix with FP16 weights µs | Matrix with FP32 weights µs | Prepacked FP32 matrix µs |
|---:|---:|---:|---:|---:|
| 2 | 53.62 | 82.08 | 86.54 | 84.71 |
| 3 | 58.17 | 70.33 | 74.17 | 72.71 |
| 4 | 66.96 | 70.58 | 74.46 | 72.75 |
| 5 | 76.33 | 70.75 | 74.38 | 73.08 |
| 6 | 87.08 | 70.75 | 74.50 | 73.08 |
| 7 | 97.46 | 71.42 | 74.79 | 73.04 |
| 8 | 107.88 | 70.75 | 74.54 | 72.88 |

The live trial used the FP32 matrix kernel without a second weight copy for six to eight rows. Narrower batches kept the installed packed projection. The branch passed all 101 checks on four seeds, including the direct comparison of query/gate, key, value and indexer projections with padded dispatches. In coding, 27 replies changed, ten previously passing answers failed and two previous failures recovered. Python dropped from 11/12 to 6/12, JavaScript from 12/12 to 8/12, and SQLite improved from 8/12 to 9/12. A smaller projection error does not guarantee the same decisions after quantized cache writes and subsequent layers.

Two matrix answers reached the 768-token output cap. The first attempt exposed a counting error in the benchmark and was discarded. The [corrected runner](../tools/coding_suite/bench.py) requires exactly 767 timed decode tokens for these replies. Prefill predicts the first token and a capped reply has no final EOS. Both were counted as failures in the full rerun. The remaining replies use the original stop-token check.

**Strict release.** The [uninstrumented worker at `fe673c3`](reference/strict-fe673c3.csv) completed the 36 fresh tasks in 47.91 decode seconds, with 44.05 seconds on the GPU. It matched every previous answer, length, finish reason and verdict, including the five known failures. Throughput was 175.64 wall, 191.03 GPU and 139.38 passing tok/s. The 12 held-out tasks ran at 174.35 wall tok/s. The per-kernel compilation interface leaves all the release arithmetic unchanged.

#### Expanding only the active expert routes

The Q3 gate/up projection counts the set bits in each expert's request mask and expands the routes inside the existing compile-time specialization. It visits active rows in ascending order and still looks up the destination slot separately for each row. The native regression checks an expert shared between rows 1 and 3, with two different output slots, and verifies that every other routed slot retains its sentinel value.

The replay used 84 route plans recorded from native coding requests at verifier widths two through eight. It used the original Kitani weights from layers 0, 9 and 21 and held the replay activations fixed. Reusing activations for four projections improved widths two and three and slowed widths seven and eight. Assigning gate and up to separate SIMD groups took 38.9% longer across 45 generated-route fixtures when enabled for all experts. All variants reproduced the FP16 gate/up outputs on their respective fixtures.

| Captured routes | Count-specialized route expansion, median paired GPU time reduction |
|---:|---:|
| 2 verifier rows | 2.85% |
| 3 verifier rows | 2.57% |
| 4 verifier rows | 2.89% |
| 5 verifier rows | 2.46% |
| 6 verifier rows | 2.14% |
| 7 verifier rows | 1.98% |
| 8 verifier rows | 2.06% |
| All 84 fixtures | 2.39% |

The specialization ran faster on 83 of 84 fixtures. All 1,935,360 routed and shared FP16 activation values matched bit for bit.

A kernel-only follow-up packed the eight three-bit slot numbers into the upper bits of the route mask. The same 84 fixtures matched bit for bit, with a median GPU time reduction of 2.89% against runtime route expansion. This trial excludes the cost of packing the slot numbers and uses a separate fixture input. The serving planner passes the existing slot table to the count-specialized kernel.

| Matched live coding run | Runtime route expansion | Count-specialized route expansion |
|---|---:|---:|
| Pooled wall decode tok/s | 170.96 | 171.46 |
| Passing tok/s | 135.67 | 136.06 |
| Held-out wall decode tok/s | 172.67 | 172.79 |
| Executable checks passed | 31/36 | 31/36 |
| Held-out executable checks passed | 9/12 | 9/12 |

All 36 replies matched in text, token usage and finish reason. The median paired wall-clock speedup was 0.24%, with a 95% task-bootstrap interval from −0.05% to +0.40%. Each arm ran once per task.

After the request-boundary restart, Pi returned the same passing 637-token answer to the cold 23,559-token interval-merging prompt. It decoded at 144.45 tok/s and processed 23,552 Engram rows and 2,886 draft-context rows on the Neural Engine. A subsequent streaming request returned `READY`.

#### Packing verifier routes into one word per expert

A Metal prototype stored each expert's eight row flags and eight three-bit slot indices in one word. The gate/up and paired down kernels recovered the indices from that word. One planner variant built the word with threadgroup atomic OR, and the other packed the existing per-row entries before compaction.

The benchmark used native route lists and Kitani weights from layers 0, 9 and 21. It reconstructed logits with the recorded expert order and timed the planner and gate/up together. At even widths from four to eight, the timed interval also included the serving paired down projection. The packed route contents, selected expert IDs, normalized weights, FP16 intermediate values and paired FP32 stream updates matched bit for bit across all 84 fixtures.

| Planner and projection replay | Fixtures with lower GPU time | Median paired GPU time reduction |
|---|---:|---:|
| Accumulate route words with atomic OR | 72/84 | 0.77% |
| Pack the existing planner slots | 57/84 | 0.29% |

The atomic variant also passed all 97 native checks. Pi retains the existing route format. The split-boundary release decoded 8,415 tokens in 47.30 seconds across the coding suite. At those output lengths, 300 tok/s would require 28.05 seconds, a 40.69% reduction in decode time.

#### Expert dispatch and preloading trials

On 36 captured routing plans with real Kitani weights, decoding each shared Q3 down block once for both rows was bit-identical and took 2.49% longer by median. Preloading one expert ahead took 3.26% longer. Issuing two loads before their dot products took 16.10% longer. Combining preloading with shared decode took 5.58% longer.

Five Q3 gate/up layouts reproduced all routed FP16 values and shared coefficients on 84 captured routing plans. Flattening the grid with adjacent experts per output tile reduced median GPU time by 0.09%. The layouts that packed multiple experts into one threadgroup or folded the expert grid into a loop took 0.64–5.38% longer. Pi continues to use the existing expert layouts.

#### Reducing the number of routed experts during verification

A native trial kept at least four of the eight routed experts per verifier row and added experts in descending score order until it retained 87.5% of the normalized routing mass. It normalized the retained weights again and used the existing Q3 expert arithmetic. The prefill and draft used the serving profile.

| Native 36-task coding suite | Eight experts | Routing mass threshold |
|---|---:|---:|
| Wall decode tok/s | 164.0 | 157.9 |
| Passing decode tok/s including time spent on failures | 96.2 | 83.1 |
| Executable checks | 25/36 | 24/36 |

Thirty-two responses changed. The held-out rate rose from 158.5 to 162.1 tok/s, with seven of twelve executable checks passing in both arms and different tasks passing. The standard eight-expert worker resumed service after the trial.

### Metal prefill timeout recovery

On December 11 a native prefill submission exceeded Metal's execution time limit while a second full-size benchmark instance was running on the 24 GiB laptop. The interactive server recovered after the competing instance stopped. Large prompt chunks are now submitted in groups of four transformer layers while preserving their original token tile size. A timeout before any response tokens are emitted triggers one cold-worker retry with a smaller prompt chunk. As of `0c640ea` the adapter sends a per-request limit on the retry. The next prompt returns to the configured size without another reload. A failure after streaming has started is surfaced to the caller. With the fix deployed, the server completed a 20,558-token prompt and generated 233 tokens. A separate 8,211-token handoff-code lookup returned the correct answer. A more demanding 17,974-token Pi lookup among numbered records completed but returned the adjacent record’s value.

### Live native coding requests on the M5 Pro

The same local HTTP endpoint served the baseline and the December 11 update in sequence. Both used the Kitani hybrid checkpoint, Q4 KV, temperature zero, seed 42, thinking off, K=7, a 0.4 confidence cutoff, a 128-row prompt lookup limit and both Neural Engine packages. The update adds up to 2,048 tokenizer-derived punctuation IDs to the draft's 32,768-row shortlist after the stop and prompt IDs. The target still verifies proposals against the full vocabulary.

| Task | Updated median wall decode tok/s, three requests | Decoded tokens per request | Executable checks |
|---|---:|---:|---|
| First-seen Python deduplication | 141.4 | 170 | 3/3 passed |
| Merge overlapping intervals | 143.7 | 576 | 3/3 passed |
| SQLite dense ranking | 149.5 | 99 | 3/3 passed |
| Edit the tokenizer to return offsets | 304.1 | 566 | 3/3 passed |

Pooled throughput on the three fresh-code tasks was 143.7 tok/s, compared with 133.6 on one warmed baseline request per task. Including the tokenizer edit gives 182.1 tok/s. Times include native drafting, verification and rollback and exclude prefill. The interval solution grew from 543 to 576 decoded tokens. Its median decode time shifted from 4.07 to 4.01 seconds. The updated tokenizer edit measured 305.1, 304.1 and 300.1 tok/s. A separate byte-range parser failed its executable checks on both profiles. A 9,572-token request through the Pi client recovered the correct handoff code and added prose despite an exact-output instruction.

On actual Kitani expert weights, parallel stable ordering of up to eight routes reduced an eight-row down projection from 117.8 to 100.1 µs in a warmed isolated run. Expert outputs matched bit-for-bit, including separate cases with duplicate and invalid indices. Batched sparse Q4 attention reduced its final reduction from 15 barriers to seven, preserving the FP32 addition order. On four query rows, GPU time fell from 18.39 to 16.23 µs at 128 cached tokens and from 109.56 to 108.18 µs at 3,000 cached tokens. The DeltaNet and QSA output projection now skips square accumulation for four to eight rows because the next mixer recomputes those norms in a fixed order. That projection ran 4.0–5.3% faster and yielded identical stream values and recomputed norms.

The eight-row hyperconnection down projection now processes two tiles of four rows in parallel. With Kitani layer-zero weights the isolated kernel took 28.7 µs, down from 35.6 µs, and both output buffers matched bit for bit. The server repeated each of the four coding tasks three times after the change. Median decode rates were 143.5 tok/s for deduplication, 146.1 for interval merging, 152.4 for SQL and 308.7 for the tokenizer edit. All twelve responses passed and matched the preceding server's text. The three fresh-code tasks pooled to 146.1 tok/s across nine requests. The preceding build measured 142.1 tok/s on one request per task. Those sample counts and normal timing variation limit attribution of the difference to the kernel.

For six to eight verifier rows, the hyperconnection norm kernel now packs activation reads for consecutive GPU lanes and computes the inverse RMS once for both projections. The packed scratch uses the QSA partial-output allocation between attention operations. Across six actual Kitani layer samples, isolated norm/down/up time fell from 184.6 to 157.1 µs at six rows, 224.5 to 185.2 µs at seven and 229.9 to 212.5 µs at eight. Normalization, projection and injection outputs matched bit for bit, including the final mixer with injection disabled. The private-build live comparison ran four tasks in each arm. All eight candidate responses passed and matched the baseline text. Three fresh tasks pooled to 156.7 tok/s on the baseline and 160.3 and 158.8 on the two packed rounds.

The deployed implementation passed all 92 native checks. One live run per fresh task pooled to 159.4 decode tok/s. The tokenizer edit passed at 320.2 tok/s. A separate 23,559-token prompt with an interval-merging request passed the executable code check at 142.1 decode tok/s. It completed in 27.44 seconds and reported 23,552 Engram rows and 2,621 draft context rows on the Neural Engine.

An instrumented run with prompt copying disabled captured 36 synthetic coding requests in Python, JavaScript and SQLite. The current Kitani target passed 18 of 24 training tasks and 6 of 12 held-out tasks. The two sets use separate task families. Two requests exhausted the 768-token cap. Across all requests, decode pooled to 155.2 tok/s, or 88.7 passing tok/s when failed outputs contributed decode time only. These are single-run measurements with trace writes enabled. The standard Pi worker resumed after capture.

### DeltaNet verifier projection and draft selection

The optional `--matrix-delta-verify` flag uses GPU SIMD-group matrix operations for seven or eight rows of the parallel verifier. The benchmark used the Kitani checkpoint’s layer-zero QKV, Z, A and B weights, synthetic inputs, and the same convolution and history update on both paths.

| Verifier rows | Scalar projection and convolution | SIMD-group matrix projection and convolution |
|---|---:|---:|
| 7 | 124.50 µs | 92.75 µs |
| 8 | 146.50 µs | 92.04 µs |

Convolution backups matched byte for byte. The maximum absolute difference in raw FP16 QKV was 0.00195. FP32 Z differed by at most 0.0000105. These single-layer timings used the Metal SDK’s default fast math. A repeat using the engine's safe math and precise functions measured 231.8 to 167.3 µs at seven rows and 246.4 to 149.9 µs at eight rows. Each timing is a median of twelve paired, warmed GPU measurements within that run. The numerical regression also passed for projection, convolution and partial recurrent rollback at both widths.

An alternating scalar/matrix/matrix/scalar test used the live Kitani profile with both Neural Engine projections and the same seed. After a warmup in each round, the three fresh-code tasks pooled to 146.1 tok/s on scalar and 157.1 tok/s on matrix, across six responses per mode. Deduplication, interval merging, SQL ranking and the tokenizer edit passed in both modes. The matrix path changed the generated interval, SQL and byte-range answers. The byte-range answer failed in both modes. The tokenizer edit matched and went from a median 307.1 to 318.0 tok/s.

The verifier also overlaps query and key normalization with recurrent-state work for three to eight rows. In safe and precise math, the three-row recurrence fell from 15.11 to 12.19 µs per layer, and the eight-row recurrence fell from 31.38 to 20.93 µs. The seven-row prefix commit on rollback fell from 20.01 to 16.11 µs. These are six-sample warm kernel medians. The native regression checks two sequences, both normalization modes and partial commits. Every tested FP32 state and FP16 output matched bit for bit.

With both DeltaNet changes live, three runs of each of the four coding tasks all passed and returned the same text and decoded token counts as the matrix projection arm above. The nine fresh requests pooled to 156.3 decode tok/s. The tokenizer edit reached a median 316.2 tok/s. This complete-request sample does not establish an additional throughput gain from the recurrence change.

A second comparison used twelve coding tasks across Python, JavaScript, TypeScript and SQL. Each mode passed eleven tasks and failed the byte-range parser. Passing output divided by the total decode time, including the failed request, rose from 117.7 to 124.2 tok/s. Each task ran once per mode. Both long website replays also stopped with a scope clarification under the matrix mode, after 844 and 918 completion tokens. The live Pi profile now uses `--matrix-delta-verify`.

A separate experimental guarded matrix output projection recomputed close logits in the scalar reduction order. All ten benchmark texts and decoded token counts matched the scalar baseline, including the known byte-range failure. Fresh tasks pooled to 146.9 tok/s across six responses. The 0.8 tok/s difference from the scalar rounds was within run-to-run variation, so the experimental projection stayed out of the serving build.

An experimental SIMD-matrix QSA input projection also reused each tile of Q, K, V and indexer weights across verifier rows. With three actual Kitani layers and synthetic inputs, seven-row kernels measured 186–254 µs on scalar and 104–148 µs on matrix. The maximum absolute projection difference across the sampled widths and layers was 0.00016. Live testing the matrix path at four to eight rows changed all five coding responses and failed the previously passing SQLite ranking task in both attempts. The live profile keeps the scalar QSA input projection.

Separately, on twelve fresh coding prompts the stock seven-token draft made 1,178 proposals. At the 4,572 positions reachable before the first rejection (including that rejection), the target’s chosen token appeared among the draft’s top sixteen candidates 93.8% of the time. The draft selected it 79.4% of the time. These measurements describe candidate availability and selection accuracy at the existing draft length.

Those full-width requests spent a median 30.43 ms in target GPU verification and 34.93 ms per draft cycle. The mean cycle was 35.30 ms. Accepting all seven proposals and emitting the target’s bonus token on every cycle at that mean time would deliver 226.6 tok/s. Reaching 300 at width eight would require a mean cycle time of at most 26.67 ms and perfect acceptance.

Across the twelve full-width responses, nine completed and passed their executable checks. The HTTP byte-range parser and LRU cache failed, and the JavaScript serializer reached its output limit. The pooled raw rate was 114.1 tok/s. Counting only tokens in completed, passing responses against the decode time of all twelve gave 62.6 tok/s. The native coding harness reports the latter metric as `passing_tokens_per_second`. These runs disabled the deployed confidence cutoff to measure full-width decisions.

An offline retrieval test searched 3.91 million public standard-library and npm tokens. Across 4,709 output positions, no matching corpus suffix provided 16 correct following tokens, even when choosing the best collision with hindsight. Five task outputs used exact native token IDs. The remaining seven used tokenized saved text with the same output count. Extending the DFlash2 block was also tested on six overlapping positions of one archived Fibonacci response using the FP32 draft reference and the original Q4 target. Two positions gained an eighth accepted token, and none reached nine. This small sample has no measured end-to-end rate.

The original offline replay used one residual stream per layer. A corrected replay used the attention mixer output from all four streams, matching where the production engine collects the five draft inputs. With the packed Q4 draft, the six overlapping Fibonacci anchors accepted `7, 7, 7, 7, 7, 5` tokens at draft width seven and `12, 11, 10, 7, 7, 5` at width fifteen. This replay used the original Q4 target and one response.

A native Kitani capture then recorded 6,046 prompt and committed decode rows across thirteen coding fixtures. Each record contains the token IDs and the five production FP32 tap vectors. Twelve tasks passed their executable checks, yielding 3,891 possible width-fifteen label windows before a task-level holdout. The capture accepted only the explicitly enumerated benchmark prompts. Out-of-branch verifier rows are excluded, and training labels end at the emitted stop token.

The native sixteen-row draft prototype verifies up to two successive groups of eight target rows. The second group runs only when the first seven proposals and the target's bonus agree with the wider draft through token eight. A matched comparison used one warmed and one measured request per task. On deduplication, interval merging and SQL ranking, the seven-token profile pooled to 158.1 decode tok/s, and the fifteen-token profile pooled to 140.7. The wider draft passed all five coding checks, including the byte-range parser that failed at width seven. Including that failure in the total decode time, the four fresh tasks delivered 89.9 passing tok/s at width seven and 143.7 at width fifteen. The tokenizer edit passed at both widths and returned identical token IDs. The wider draft reached the second verifier 54 times in 405 wide-draft attempts across the five measured requests. Pi serves the seven-token profile after the trial.

A paired native capture with draft-context overlap recorded both draft widths at the same positions on 36 fresh coding tasks. The target used the seven-token draft to generate, and all 36 responses matched the preceding capture in text, token counts and finish reason. After excluding 85 positions with fewer than 15 known following tokens, the wider draft reproduced all seven short-draft proposals on all 2,043 positions. On 828 held-out positions, the longer draft matched the first eight proposals 109 times. The existing 0.4 confidence cutoff left enough proposals to launch the second verifier at 83 positions.

| Replay on 828 held-out positions | Emitted tokens including target bonuses | Estimated decode tok/s |
|---|---:|---:|
| Seven-proposal serving policy | 3,230 | 154.5 |
| Fifteen proposals with split verification | 3,508 | 147.2 |
| Fifteen proposals after a fully accepted seven-proposal step | 3,359 | 153.9 |
| Best split-verifier choice with advance knowledge of accepted tokens | 3,427 | 157.1 |

The seven- and fifteen-proposal calls took median wall times of 2.46 and 4.08 ms on the held-out positions. The wider call used an already populated draft KV cache. The replay holds generation positions fixed and uses median target costs from the training split for alternate verifier widths, with zero additional charge to bridge the two verifier calls. The hypothetical single-pass verifier would need to average at most 10.07 ms per cycle after drafting to reach 300 tok/s on these confidence-gated proposals. Pi serves the seven-proposal policy.

#### Packing DeltaNet verifier matrix operands

The native verifier packs each eight-channel Q4 projection tile in SIMD lane order and stores its centered FP16 biases. It packs the live FP32 input rows into the same fragment order. The existing matrix multiply, causal convolution and prefix rollback retain their operation order. The cached weight copy occupies 407.11 MiB and is enabled when the estimated target and draft allocations fit together in the Metal working set.

| Isolated projection and convolution | Fixtures with lower GPU time | Median paired GPU time reduction |
|---|---:|---:|
| Pack inputs | 20/21 | 2.63% |
| Pack weights | 20/21 | 4.81% |
| Pack both operands | 21/21 | 5.84% |

The benchmark used Kitani weights from three DeltaNet layers and widths two through eight. It included the input transpose and compared QKV, Z, A, B, the convolution output, and both convolution-state buffers bit for bit. The native regression also compared the state after partial rollback.

The same activation transpose was slower on the routed expert gate/up projection. On the 84 previously recorded route fixtures, median projection time increased by 2.20% including the transpose, or 1.20% with the inputs packed before timing. The outputs and shared-expert coefficients matched bit for bit. Pi uses the existing expert layout.

| Paired 36-task live run | Serving DeltaNet projection | Packed DeltaNet projection |
|---|---:|---:|
| Pooled wall decode tok/s | 180.50 | 182.41 |
| Pooled GPU decode tok/s | 190.95 | 193.20 |
| Passing tok/s | 143.25 | 144.75 |
| Held-out wall decode tok/s | 178.01 | 180.34 |
| Executable coding checks passed | 31/36 | 31/36 |
| Held-out checks passed | 9/12 | 9/12 |

All 36 replies matched in text, token usage and finish reason. Both test arms held the packed weights resident. The candidate used them on all 1,973 recorded verifier cycles. The paired wall-throughput change was +1.05%, with a task-bootstrap 95% interval of +0.56% to +1.50%.

The request-boundary restart passed the cold 23,559-token check. The identical 637-token reply decoded at 149.34 tok/s. The Neural Engine processed 23,552 Engram rows and 2,840 draft-context rows.

#### Caching DFlash2 selector rows

Both greedy and sampled drafts reuse exact FP16 rows from the predecessor and successor codebooks. Two direct-mapped CPU caches store 4,096 and 16,384 rows respectively. Each slot holds the full token ID and 256 coefficients, for about 10.08 MiB total. A collision replaces the slot from the mapped checkpoint. Reloading the draft replaces both caches. The native fixture forces collisions and checks scores and token IDs against uncached selection.

The paired test used the same Kitani weights, fitted Q4 draft, packed QSA and tiled Neural Engine paths in both arms. Each task ran twice with alternating order, temperature zero, reasoning disabled and a 768-token limit. The only switch was whether the selector reused rows. The 36 replies matched in text, token usage, finish reason and pass status. Both arms recorded the same position, width and accepted count across 1,973 cycles.

| Paired 36-task live run | Mapped selector rows | Cached selector rows |
|---|---:|---:|
| Pooled wall decode tok/s | 176.68 | 179.05 |
| Pooled GPU decode tok/s | 192.75 | 192.85 |
| Passing tok/s | 140.21 | 142.09 |
| Held-out wall decode tok/s | 173.11 | 176.71 |
| Executable coding checks passed | 31/36 | 31/36 |
| Held-out checks passed | 9/12 | 9/12 |

Decoding 8,415 tokens took 47.63 seconds with mapped rows and 47.00 seconds with cached rows. Pooled throughput rose **1.34%**. Resampling paired tasks 10,000 times gave a 95% interval of +0.43% to +2.35%. The cache served 12,147 of 13,811 predecessor lookups (87.95%) and 207,895 of 220,976 successor lookups (94.08%). Time between returning from the GPU draft and finishing candidate selection fell from 1.272 to 0.774 seconds, a 39.16% reduction. Target GPU execution alone took 38.95 seconds in the cached arm.

The deployed worker at `ef61979` then ran all 36 tasks without diagnostic instrumentation. It produced the same 8,415 tokens in 48.38 seconds and used the Neural Engine for 12,837 draft-context rows. All replies also matched the earlier 182.41 tok/s DeltaNet run. The [per-task table](reference/selector-ef61979.csv) contains native wall decode times in milliseconds, GPU rates and SHA-256 hashes of the shared UTF-8 replies. For each run, divide total decoded tokens by total decode seconds. Passing throughput excludes failed tokens from the numerator and retains all decode seconds.

| Deployed worker | All 36 tasks | Held-out 12 tasks |
|---|---:|---:|
| Wall decode tok/s | 173.94 | 174.55 |
| GPU decode tok/s | 191.76 | 189.69 |
| Passing tok/s | 138.03 | 122.43 |
| Executable checks | 31/36 | 9/12 |

After the request-boundary restart, the cold 23,559-token check returned the identical passing 637-token reply at 145.81 decode tok/s. The Neural Engine processed 23,552 Engram rows and 2,840 draft-context rows. Pi streaming passed.

#### Cost of fully accepted verifier cycles

The instrumented selector-cache run at `ef61979` recorded 1,973 cycles. Of those, 1,178 accepted every proposal and spent zero time on rollback. This subset isolates the cost of producing and checking a successful batch before the parallel mixer change. Each row reports arithmetic means over the fully accepted cycles of that width. The rate counts the accepted proposals plus the target's bonus token. The last column gives the wall time available at 300 tok/s.

| Width | Fully accepted cycles | Target GPU ms | Draft wall ms | Total wall ms | Cycle rate (tok/s) | Budget ms |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 226 | 13.66 | 2.79 | 16.85 | 118.7 | 6.67 |
| 3 | 135 | 15.48 | 2.77 | 18.91 | 158.6 | 10.00 |
| 4 | 112 | 17.48 | 2.81 | 21.19 | 188.7 | 13.33 |
| 5 | 115 | 19.41 | 2.85 | 23.28 | 214.8 | 16.67 |
| 6 | 78 | 20.80 | 2.97 | 25.04 | 239.6 | 20.00 |
| 7 | 87 | 23.11 | 2.86 | 27.17 | 257.6 | 23.33 |
| 8 | 425 | 25.57 | 2.84 | 29.62 | 270.1 | 26.67 |

At eight rows the target left 1.10 ms for all other work. Drafting alone used 2.84 ms. Even this favorable subset would need about 2.95 ms less wall time per cycle at the same width. Through width six, target GPU time alone exceeded the budget. Selection by acceptance favors easy continuations, so the rates in this table cannot substitute for whole-task throughput.

#### Single-pass verification of longer drafts

On M5 Pro with the `10895d6` serving weights and configuration, a diagnostic ran both versions of the full-vocabulary target head on 144 positions from the 36-task Kitani coding suite. Each task contributed one position per width. The probe used recorded fifteen-proposal DFlash2 drafts, prioritizing positions where the confidence policy retained enough proposals for the measured width. The engine restored the native state after each shadow pass. All 36 serving responses matched the control in text, decoded length and finish reason, with 25 executable checks passing.

| Target rows including anchor | Standard head, median target wall ms | MPP head, median target wall ms | Standard head, perfect-accept tok/s | MPP head, perfect-accept tok/s |
|---|---:|---:|---:|---:|
| 8 | 43.65 | 45.18 | 167.2 | 162.0 |
| 9 | 48.29 | 49.02 | 171.0 | 168.5 |
| 12 | 59.62 | 58.71 | 188.2 | 190.6 |
| 16 | 67.28 | 66.23 | 224.6 | 227.5 |

Both heads selected the same argmax at every probed row. The ceilings in the table divide the total rows by the measured target wall time plus the paired replay's wider draft wall time, assuming every proposal matches. They exclude checkpoint save and restore, draft tap updates and partial-prefix replay. Save and restore together took a median 2.77–2.83 ms across the four widths. At sixteen rows, five held-out positions passed the confidence gate for all fifteen proposals. Their MPP head estimate was 187.5 tok/s with the recorded proposals and 223.9 tok/s with perfect acceptance. These timings cover the existing prefill-derived verifier and its two head choices.

A second shadow run lowered the threshold for MPP dense target projections from 32 rows to the probed widths, keeping the standard output head. The run covered 48 positions from the 12 held-out tasks.

| Target rows | Standard dense projections, median target wall ms | MPP dense projections, median target wall ms |
|---|---:|---:|
| 8 | 43.84 | 54.87 |
| 9 | 49.11 | 58.52 |
| 12 | 59.80 | 65.00 |
| 16 | 67.37 | 67.11 |

Seven positions changed at least one prediction after the first rejected proposal. The accepted prefix and bonus token agreed at every position. The alternate dense path was slower through twelve rows and improved the sixteen-row median by 0.26 ms. The serving profile uses the existing verifier.

#### Sixteen rows on the native decode kernels

A shadow verifier ran two eight-row tiles through the native decode kernels at one archived draft position in each of the 36 fresh coding tasks. Each layout had a warm run followed by a timed run from the same checkpoint. All layouts matched all sixteen target predictions and the saved native prefix state byte for byte. All 36 responses matched the serving control in text, decoded length and finish reason, with 25 executable checks passing.

| Target verifier layout | Median target wall ms | Median target GPU ms | Estimated tok/s with recorded proposals | Perfect-acceptance ceiling tok/s |
|---|---:|---:|---:|---:|
| Two successive native passes | 52.579 | 52.390 | 129.13 | 281.74 |
| Interleave the two tiles by layer | 52.654 | 52.428 | 128.89 | 281.22 |
| Interleave by stage within each layer | 50.836 | 50.624 | 133.43 | 291.13 |
| Interleave stages and share expert gate/up weight reads | 50.502 | 50.257 | 134.06 | 292.49 |
| Share expert gate/up weight reads and submit the head once | 51.155 | 50.877 | 132.57 | 289.25 |

The estimates include the measured target wall time and the corresponding fifteen-proposal draft wall time. They exclude checkpoint copies, rollback and draft-state updates. Across the 36 positions the recorded drafts emitted 264 tokens including target bonuses. Thirteen positions passed the confidence gate for all fifteen proposals. At the five held-out positions that cleared this gate, the shared expert gate/up layout emitted 67 tokens at an estimated 242.87 tok/s, with a ceiling of 289.99 tok/s under perfect acceptance. The full-width replay ran at all 36 positions to compare layouts.

A paired repeat at the same 36 positions also shared weight decoding for the DeltaNet input projections. The convolution processed the two tiles in sequence, and each tile ran the existing recurrent update. Predictions and saved prefix state again matched byte for byte. The serving responses again matched all 36 control responses and passed 25 checks.

| Target verifier layout | Median target wall ms | Median target GPU ms | Estimated tok/s with recorded proposals | Perfect-acceptance ceiling tok/s |
|---|---:|---:|---:|---:|
| Interleave by stage within each layer | 50.833 | 50.613 | 133.29 | 290.81 |
| Share expert gate/up weight reads | 50.562 | 50.312 | 134.08 | 292.53 |
| Also share DeltaNet input weight decoding | 49.993 | 49.676 | 135.55 | 295.73 |

With shared DeltaNet input weight decoding, the five held-out full-confidence positions reached an estimated 246.28 tok/s with the recorded proposals and 294.07 tok/s with perfect acceptance. This remains a shadow test. Pi serves the seven-proposal profile, which measured 164.0 decode tok/s on the 36-task suite.

Three further paired runs used the same 36 draft positions and kept the shared DeltaNet input and expert gate/up changes as their controls. Every layout matched all sixteen predictions and the saved prefix state byte for byte. Each run's 36 serving responses matched the Pi control in text, decoded length and finish reason, with 25 checks passing.

| Change to the sixteen-row verifier | Median target wall ms | Median target GPU ms | Paired control GPU ms |
|---|---:|---:|---:|
| Reuse expert down weight reads and write partial products for ordered reduction | 50.201 | 49.949 | 49.669 |
| Reuse expert down weights within four-row groups and reduce in registers | 52.231 | 51.928 | 49.669 |
| Share QSA input weights across both tiles | 50.756 | 50.415 | 49.636 |
| Also share the QSA and DeltaNet output projection weights | 52.837 | 52.580 | 49.636 |
| Compute both tiles' mixed activations directly into shared scratch | 49.432 | 49.250 | 49.761 |
| Also route both tiles in one pass and build one expert union | 49.062 | 48.857 | 49.761 |

The shared scratch removes the two activation copies before both the DeltaNet input projection and the expert gate/up projection. The paired router reuses the original top-k selection order and softmax reduction. Across all 36 anchors this layout raised the perfect-acceptance ceiling to 300.49 tok/s. The estimate with the recorded proposals was 137.73 tok/s. On the five held-out anchors that passed the confidence gate for all fifteen proposals, those estimates were 298.26 and 249.79 tok/s, respectively.

Metal timestamps on the fused control measured one sixteen-row verification at each of the twelve held-out tasks. The instrumented median was 52.031 ms, with shorter times measured in the runs without stage timestamps. Routing, gate/up and down together accounted for a median 45.6% of profiled GPU time per anchor. All twelve serving responses matched the control, with seven checks passing.

| GPU stage | Median ms across twelve held-out anchors |
|---|---:|
| Hyperconnections across the layers | 8.799 |
| DeltaNet input | 5.260 |
| DeltaNet recurrence and output | 4.029 |
| QSA and output | 5.218 |
| MoE routing | 1.991 |
| MoE gate/up and expert union | 13.478 |
| MoE down and injection | 8.220 |
| Engram | 0.387 |
| Final Hyperconnection and vocabulary head | 4.574 |

The 828 held-out anchors from the paired draft capture also provided a width-policy replay. A sixteen-row verify was charged 48.99 ms, the training split median with shared scratch and routing, plus its own recorded draft time. The shorter path used its measured cycle costs. The replay gives the wider path the benefit of an already populated draft cache and excludes additional rollback and state-update costs.

| Width choice at 828 held-out anchors | Emitted tokens including target bonuses | Estimated decode tok/s |
|---|---:|---:|
| Serving seven-proposal policy | 3,230 | 154.55 |
| Always verify sixteen rows | 3,715 | 84.50 |
| Verify sixteen rows after a fully accepted seven-proposal step | 3,382 | 140.99 |
| Run the wide draft first and verify sixteen rows at 0.4 joint confidence | 3,297 | 146.79 |
| Best width with advance knowledge of accepted tokens | 3,454 | 158.23 |

Only six held-out anchors accepted all fifteen proposals. The last row selects the sixteen-row path at 42 anchors using hindsight and incurs no width-selection cost. The best tested policy on the passing training tasks used the serving width. Pi continues to use that width.

#### Vocabulary coverage and longer native drafts

A native shadow run captured the fifteen-proposal draft's last MLP activations, scores and candidate IDs at 2,128 positions across the 36 coding tasks. It provided 2,043 windows with fifteen known target labels. Its drafting scores and paths matched the previous capture. All serving responses matched in text, decoded length and finish reason, with 25 checks passing.

| Candidate availability on 828 held-out anchors | Accepted proposals before the first miss | Anchors matching all 15 | Estimated tok/s with sixteen-row verification |
|---|---:|---:|---:|
| Native selector, confidence cutoff removed | 2,887 | 6 | 84.49 |
| Perfect ranking within the original top sixteen candidates | 5,063 | 51 | 133.98 |
| Target token anywhere in the 32,768-token shortlist | 8,667 | 417 | 215.95 |
| Target token available at every position | 12,420 | 828 | 301.30 |

The estimates add one target bonus token per anchor and charge the measured fifteen-proposal draft time and 48.99 ms for each verifier call. An adaptive replay with advance knowledge of the accepted prefix and a choice of seven or fifteen proposals reached 185.35 tok/s for the top-sixteen oracle and 255.45 tok/s for the full-shortlist oracle. This assumes the oracle incurs zero extra selection, scoring and rollback costs.

A second native shadow run compared the same draft at fifteen and twenty-three proposals with the serving shortlist and the full vocabulary. The table uses the 806 held-out positions with 23 known target labels. Both widths used the same populated KV ring and proposal selection. All twelve serving responses matched the control, including the seven that passed their checks.

| Proposals | Draft vocabulary | Median draft wall ms | Accepted with 0.4 cutoff | Accepted without cutoff | Anchors accepting at least 15 |
|---|---|---:|---:|---:|---:|
| 15 | 32,768 tokens | 4.072 | 2,580 | 2,768 | 6 |
| 15 | Full vocabulary | 8.266 | 3,102 | 3,334 | 15 |
| 23 | 32,768 tokens | 5.108 | 2,583 | 2,775 | 6 |
| 23 | Full vocabulary | 11.481 | 3,106 | 3,347 | 15 |

Neither twenty-three-proposal arm matched all 23 labels at any anchor, even with advance knowledge of the target token within each row's top sixteen candidates. Full-vocabulary scoring improved the first fifteen predictions and roughly doubled the median cost of the fifteen-proposal draft.

A separate target shadow run verified three eight-row tiles at one position from each held-out task. It used recorded shortlist proposals, prioritizing positions where the confidence cutoff retained at least fifteen proposals, then positions with longer accepted prefixes. All three layouts matched all 24 predictions and the saved prefix state byte for byte. All twelve serving responses matched the control, with seven checks passing.

| Twenty-four-row native verifier | Median target wall ms | Median target GPU ms | Estimated tok/s with recorded proposals | Perfect-acceptance ceiling tok/s |
|---|---:|---:|---:|---:|
| Three successive eight-row passes | 78.940 | 78.750 | 150.75 | 285.63 |
| Interleaved tiles with shared activation scratch and expert routing | 73.096 | 72.902 | 161.99 | 306.92 |
| Also share DeltaNet input weight decoding | 72.057 | 71.870 | 164.01 | 310.76 |

The estimates include the measured draft wall time and exclude checkpoint copies, rollback and draft-state updates. The recorded drafts emitted 152 tokens including target bonuses at the twelve selected positions. The complete 806-position replay in the preceding table reflects the acceptance distribution more broadly. Pi serves the seven-proposal policy.

#### Dynamic draft vocabulary with a projected head

A vocabulary screen used a rank-256 PCA basis fitted to 8,520 native draft activations from passing training tasks. It projected the full vocabulary into this space, stored the projection weights in Q4 and split the vocabulary into 128 fixed, shuffled partitions. The GPU selected up to four candidates per partition and scored those 512 candidates with the original model weights. The existing CPU selector and the full-vocabulary target verification remained in the decoding path. The projected catalog occupies about 34 MiB before the bias, token map and basis.

The isolated Metal 4 benchmark used the native Q4 head and actual draft activations. The head timings include the projection, selection and exact rescoring for the screen. They exclude the draft layers and CPU selector. The median is from 18 fixtures with five timed passes per layout. Proposal counts cover a separate held-out split of 828 anchors, using the same target output and the serving 0.4 confidence cutoff.

| Proposals | Draft head | Median GPU ms | Accepted on 828 held-out anchors | Target rows at the cutoff |
|---|---|---:|---:|---:|
| 7 | Serving 32,768-token shortlist | 0.342 | 2,402 | 4,491 |
| 7 | Full vocabulary | 2.320 | 2,715 | 4,608 |
| 7 | Projected screen, 512 candidates | 0.331 | 2,717 | 4,609 |
| 15 | Serving 32,768-token shortlist | 0.720 | 2,693 | 5,270 |
| 15 | Full vocabulary | 4.931 | 3,238 | 5,607 |
| 15 | Projected screen, 512 candidates | 0.441 | 3,238 | 5,607 |

On the 164 validation anchors, the screen and the full scan both accepted 634 at width seven and 749 at width fifteen. A 256-candidate screen accepted 2,721 held-out proposals at width seven and 3,239 at width fifteen, using 15 and 20 more target rows than the 512-candidate screen respectively. The 512-candidate path used the original Q4 head for its final scores in both the isolated probe and the native request comparison.

The 512-candidate path also ran one native request per task in the 36-task suite with seven proposals, the serving target and matching seeds. The comparison used the archived serving run. The screen changed 25 answer texts, recovered server assignment, independent sum and first-or-change, and regressed exact steps, residue inverse, price drops and exact tags. Passing tok/s counts only passing output against the total decode time, including failures. Pi resumed service with the fixed shortlist.

| Live native request metric | Serving shortlist | Projected screen |
|---|---:|---:|
| Coding checks passed | 25/36 | 24/36 |
| Held-out checks passed | 7/12 | 5/12 |
| All decoded tok/s | 163.97 | 167.13 |
| Passing tok/s | 96.18 | 86.59 |
| Held-out passing tok/s | 75.92 | 53.04 |

Eight targeted live comparisons reproduced the first differences between the fixed shortlist and the screen from exact emitted token IDs. The final target hidden vectors already differed at those positions, with relative RMS differences from 2.2% to 26.8%. Four first divergences occurred in the same verifier width and at the same row index in both runs. The separate generation histories had diverged numerically before those token choices.

A replay restored the same checkpoint at each of the eight affected positions and varied target width, matrix DeltaNet and the QSA path. All arms agreed on the first two argmax predictions. With scalar DeltaNet and the existing router, fifteen of sixteen row comparisons first differed at layer-zero MoE between widths two and eight. The remaining row first differed at layer-one MoE. Using the router's compact FP32 accumulation for every width made all captured stages bit-identical at widths two, four, six and eight. Switching from scalar to matrix DeltaNet still changed the layer-zero attention state. In a live run, the compact router alone with the projected screen passed 25 of 36 checks, including six of twelve held-out checks, at 166.68 raw decode tok/s and 96.20 passing tok/s.

A further native trial used the compact router and one matrix DeltaNet projection across verifier widths two through eight. In a separate layer-zero check with Kitani weights, the matrix path produced bit-identical common-prefix projection values, convolution outputs and saved convolution backups at all seven widths. The request comparison kept the scalar QSA path across widths. The two draft heads alternated on the same worker for each coding task at temperature zero. All 36 texts, decoded lengths and finish reasons matched between draft heads. The projected head reduced their pooled decode time from 52.53 to 49.49 seconds for the same 8,415 decoded tokens.

| Native coding metric | Serving profile | Consistent verifier with fixed shortlist | Consistent verifier with projected screen |
|---|---:|---:|---:|
| Coding checks passed | 25/36 | 31/36 | 31/36 |
| Held-out checks passed | 7/12 | 9/12 | 9/12 |
| All decoded tok/s | 163.97 | 160.19 | 170.05 |
| Passing tok/s | 96.18 | 127.13 | 134.95 |
| Held-out passing tok/s | 75.92 | 109.41 | 119.87 |

Both consistent-verifier arms recovered eight previously failing tasks and regressed exact steps and exact tags. The serving figures are from the archived run. This trial covered the short coding suite. Pi resumed the serving profile pending long-context validation of the consistent verifier.

#### Integrated server validation

The native server exposes the two changes as `--consistent-verify` and `--draft-screen`. The catalog is checked against the original target language head and DFlash2 checkpoint. The packer reproduced the four prototype tensors byte for byte. The native test also requires matrix projection values to match over the common prefix at every width from two through eight.

The production configuration passed all six cold coding requests from 3,431 to 23,559 prompt tokens. Each request ran once per profile. The baseline results come from the previous native release. Decode time excludes prefill and counts every decoded token, including longer passing answers.

| Cold coding task | Prompt tokens | Baseline decode tok/s | Consistent verifier and projected screen decode tok/s |
|---|---:|---:|---:|
| SQLite dense ranking | 3,431 | 152.78 | 173.45 |
| Run-length encoding | 6,075 | 162.23 | 151.53 |
| Topological ordering | 10,159 | 159.00 | 171.21 |
| Tokenizer edit | 13,242 | 120.54 | 126.09 |
| Employee-manager salary query | 17,288 | 133.37 | 173.68 |
| Interval merging | 23,559 | 151.17 | 142.38 |
| Pooled | | 145.92 | 144.75 |

The production configuration decoded 1,726 tokens over 11.92 seconds, compared with 1,492 tokens over 10.23 seconds on the baseline. The longest request prefilled at 1,013.64 tok/s and processed 23,552 Engram rows and 2,886 draft-context rows on the dedicated Neural Engine.

The production run matched all 36 responses from the native projected-screen prototype in text, decoded length and finish reason. Pi switched to the production configuration at a request boundary after the long-context checks. The native verification suite reported 94 passes, and the Python suite ran 40 tests with two skips.

| Fresh coding metric | Previous Pi profile | Production Pi profile |
|---|---:|---:|
| Checks passed | 25/36 | 31/36 |
| Held-out checks passed | 7/12 | 9/12 |
| Pooled decode tok/s | 163.97 | 170.11 |
| Passing tok/s | 96.18 | 135.00 |
| Held-out passing tok/s | 75.92 | 120.29 |
| Decode time across all 36 requests | 53.33 s | 49.47 s |

#### Reply format after a reasoning retry

The guard caught the reported repetitive passage after 248 tokens in a replay using the local tokenizer. The retry now asks for the original output format explicitly. These live examples each triggered recovery on the native Pi worker. Output usage includes the initial reasoning pass and the retry.

| Live check | Output cap | Output tokens | Result |
|---|---:|---:|---|
| Integer only | 64 | 54 | Returned exactly `391` and stopped. The previous instruction added prose and hit the cap. |
| JSON array only | 64 | 63 | Returned `[23, 29, 31]` without a code fence. |
| SQLite statement only | 128 | 116 | Returned one statement that produced the expected count. |
| Structured tool call | 128 | 128 | The output cap interrupted the closing tag. |
| Same structured tool call | 192 | 177 | Returned one parsed call with the expected arguments. |

The same worker passed an independent streaming smoke test. A separate comparison that supplied the retry instruction directly still missed the exact ASCII-digit regex on one formatting fixture.

#### Predicting rejected rows during verification

An instrumented native verifier recorded eight intermediate target activations from layers 8 through 36. It also recorded the original DFlash2 candidates and the full-vocabulary target prediction for each verified position. The run reproduced all 36 production replies and 31 executable passes. It captured 1,970 verifier cycles, with 1,052 from passing training tasks and 730 from held-out task families.

The replay scored the original sixteen DFlash2 candidates with the unchanged target language head at each captured depth. A classifier estimated whether each candidate would survive full verification. The proposed policy dropped the verifier suffix after the first predicted mismatch, leaving at least two target rows. Any emitted token still needed full target verification. A draft-only control used proposal margins, ranks, probabilities, and the current position.

| Held-out verifier replay | Estimated tok/s | Ideal cutoff with the first rejected position known |
|---|---:|---:|
| Keep the production widths | 173.49 | — |
| Draft scores before verification | 175.30 | 192.96 |
| Draft scores and target scores through layer 8 | 172.48 | 188.73 |
| Through layer 12 | 172.57 | 186.68 |
| Through layer 20 | 172.49 | 182.71 |
| Through layer 28 | 172.28 | 178.91 |
| Through layer 36 | 172.18 | 175.26 |

The replay used recorded draft and verifier times. It estimated savings from the training-set median time by width, prorated by the fraction of target layers remaining, and charged 0.20 ms on eligible cycles to score and split the verifier. The ideal cutoff column assumes no overhead and preserves the full accepted prefix. These estimates use fixed positions and skip the cost of changing later draft anchors.

The draft-only policy also ran live. Each of the 36 prompts ran once per arm on the same native worker, alternating which arm ran first. Both arms passed the same 31 checks. Thirty-five responses matched token for token. The changed response passed both times and grew from 382 to 388 decoded tokens.

| Native coding comparison | Production widths | Draft scores choose shorter widths |
|---|---:|---:|
| All 36 tasks, pooled decode tok/s | 169.36 | 170.82 |
| All 36 tasks, passing tok/s | 134.40 | 135.58 |
| Held-out tasks, pooled decode tok/s | 170.29 | 172.24 |
| Held-out checks passed | 9/12 | 9/12 |
| Target rows | 10,960 | 10,204 |
| Verifier cycles | 1,970 | 2,072 |

On the 35 token-identical responses, the median paired change was +1.53%, with a 95% task-bootstrap interval from −0.21% to +2.53%. Pi kept the production policy.

#### Choosing verifier widths across complete coding trajectories

The deployed DFlash2 checkpoint scored all 8,415 positions with a known successor in the 36 coding responses. A native forced-token pass populated the draft context ring. Each draft attended only to the earlier positions in that ring. At 1,912 comparable production anchors, the replay matched all seven proposals at 1,280 anchors and the matching-prefix length at 1,692. The timing replay used the live scores at anchors recorded online and the forced-token scores at newly reached anchors. A chosen width determines the next anchor as well as the current verifier cost.

| Full-trajectory replay on twelve held-out tasks | Estimated decode tok/s | Target rows |
|---|---:|---:|
| Serving cutoff of 0.40 | 174.60 | 4,024 |
| Cutoff of 0.45 selected on training tasks | 176.08 | 3,917 |
| Conditional acceptance model with family-held-out tuning | 175.33 | 3,949 |
| Always verify all seven proposals | 153.39 | 5,520 |
| Best timing with advance knowledge of each accepted length | 207.01 | — |

The conditional model used candidate confidence, margin, entropy, position and depth. Target timings used the training medians by width and rollback outcome. The final row optimizes all width choices in hindsight at the existing seven-proposal limit. It measures the remaining opportunity from width selection with these recorded drafts.

| Paired 36-task live run | Cutoff of 0.40 | Cutoff of 0.45 |
|---|---:|---:|
| Pooled wall decode tok/s | 176.65 | 177.88 |
| Passing tok/s | 140.19 | 141.16 |
| Held-out wall decode tok/s | 173.75 | 175.78 |
| Target rows issued by the native verifier | 10,432 | 10,160 |
| Verifier cycles | 1,947 | 1,973 |
| Executable coding checks passed | 31/36 | 31/36 |
| Held-out checks passed | 9/12 | 9/12 |

All 36 live replies matched in text, token usage and finish reason. The median paired rate increase was 1.29%, with a 95% task-bootstrap interval of +0.14% to +2.03%. Pi uses the 0.45 cutoff. After the restart, the same cold 23,559-token prompt returned its passing 637-token reply at 146.32 decode tok/s. Both Neural Engine paths processed rows and the streaming request returned `READY`.

#### Draft fitting and acceptance

A native shadow run tested whether replacing the first few DFlash2 mask embeddings with draft predictions would improve the remaining proposals. It reran all five draft layers using the same context ring, then scored the suffix through the projected vocabulary and exact Q4 head. The production verifier still decided every emitted token. The shadow worker matched all 36 production responses in text, token usage, and finish reason, with 31 passing checks. Of 1,970 captured draft cycles, 1,831 had 23 forward target labels, including 691 held-out windows. Acceptance below is the length of the matching prefix against those labels. The timings measure each native draft pass and include embedding writes and candidate selection.

| Draft on 691 held-out windows | Median draft pass ms | Matching tokens before cutoff | Matching tokens at 0.4 cutoff | Windows matching 15 or more before cutoff | Windows matching all 23 |
|---|---:|---:|---:|---:|---:|
| Stock seven proposals | 2.439 | 2,401 | 2,245 | — | — |
| Fifteen proposals with masks | 3.756 | 2,858 | 2,616 | 9 | — |
| Twenty-three proposals with masks | 4.611 | 2,867 | 2,623 | 9 | 0 |
| Rerun twenty-three with first two embeddings replaced | 4.619 | 2,534 | 1,952 | 6 | 0 |
| Rerun twenty-three with first four embeddings replaced | 4.616 | 2,423 | 1,586 | 2 | 0 |
| Rerun twenty-three with first seven embeddings replaced | 4.615 | 2,622 | 1,464 | 2 | 0 |
| Rerun twenty-three with first four embeddings blended halfway | 4.618 | 2,822 | 1,902 | 8 | 0 |
| Rerun twenty-three with first seven embeddings blended halfway | 4.620 | 2,864 | 1,564 | 9 | 0 |

Every rerun also paid for the initial seven-proposal pass. Among the 168 held-out windows where both unmodified drafts got the first seven tokens right, blending those embeddings halfway matched 463 suffix tokens compared with 466 for the unmodified twenty-three-proposal draft. A timing replay charged 48.993 ms for sixteen verifier rows and 72.057 ms for twenty-four, from the native wide-verifier measurements. It used the captured draft and verifier times for the stock path and gave the wide paths credit for every matching proposal before the confidence cutoff. Always verifying fifteen estimated 97.36 tok/s and the fastest rerun estimated 65.00 tok/s, compared with 168.67 tok/s for stock over the same anchors. Choosing with advance knowledge of every accepted length estimated 173.92 tok/s. The confidence policy selected on 960 passing training windows kept the stock draft. These rates replay the same anchor positions and differ from end-to-end throughput measurements.

#### Extending drafts by matching code patterns

A trajectory replay appended code tokens to the existing DFlash2 proposals after the 0.45 confidence cutoff. It searched the committed prefix and 9,011 tokens from 51 passing training responses. One variant matched exact token sequences. The other matched the same punctuation and keyword sequence while allowing identifiers and numbers to change. A retrieved reference to a renamed identifier was substituted with the corresponding token from the current context. Each training task excluded its own family from the search. A consensus policy extended the prefix one token at a time using votes from distinct matching sources. Policy thresholds were selected on the training split.

| Full-trajectory replay | Held-out decode tok/s | Extensions on twelve held-out tasks |
|---|---:|---:|
| Serving draft and cutoff | 176.08 | 0 |
| Exact token matching | 175.43 | 12 |
| Identifier-aware matching | 175.91 | 23 |
| Both matching methods | 175.91 | 23 |
| Token-by-token consensus across both methods | 176.14 | 23 |

Across all 965 held-out positions where the first seven proposals were correct at the serving cutoff, exact matching could supply at least one more correct token at 247 positions. Identifier-aware matching could do so at 378 positions. Combining both methods raised coverage to 454 positions, with all eight additional tokens available at 17 positions. These counts choose the best match in hindsight.

With measured wide-verifier timing, an oracle selecting the best policy and suffix length reached 211.92 tok/s compared with 207.02 for width selection alone. Giving every extension the eight-row verifier's cost raised the retrieval ceiling to 222.44 tok/s. The live verifier and draft policy remain as measured in the cutoff comparison.

#### Training the suffix draft on seven known tokens

The fitted draft learned to continue after seven supplied token embeddings. The fit folded group-bias updates into the deployed Q4 draft and used the archived target scores where they agreed with the emitted tokens. On the offline held-out split, the fifteen-proposal draft matched 738 suffix tokens after the known prefix, compared with 508 before fitting. The twenty-three-proposal draft matched 723, compared with 492.

The native shadow reproduced all 36 production replies and all 31 executable passes. It retained 518 windows with complete labels where the first draft reached seven proposals at the 0.45 confidence cutoff. On 138 held-out windows, all seven of those proposals matched the emitted target tokens.

| Native replay on those 138 held-out windows | Matching tokens after the first seven | Matching suffix at the cutoff | Windows with 15 or more matches | Optimistic decode tok/s |
|---|---:|---:|---:|---:|
| Original seven-proposal draft | 0 | 0 | 0 | 269.71 |
| Original fifteen-proposal draft with masks | 418 | 356 | 7 | 199.41 |
| Original fifteen-proposal draft with supplied prefix | 201 | 179 | 2 | 171.07 |
| Trained fifteen-proposal draft with supplied prefix | 303 | 277 | 4 | 184.41 |
| Original twenty-three-proposal draft with masks | 426 | 363 | 7 | 139.94 |
| Original twenty-three-proposal draft with supplied prefix | 201 | 179 | 2 | 119.36 |
| Trained twenty-three-proposal draft with supplied prefix | 299 | 281 | 4 | 128.30 |

The timing replay adds each measured wide draft call and the previously measured wide target cost to the initial seven-proposal draft call. It gives the longer paths credit for all matches before the first rejection and assumes advance knowledge that the initial seven are correct. The fifteen-proposal fitted path averaged 10.20 emitted tokens including the target bonus. It would need about 34 ms per full cycle to reach 300 tok/s on these selected anchors. The target pass alone currently costs about 49 ms.

The native prefill path can also collect draft training examples in batches. On all 36 synthetic coding requests, it consumed the archived prompt followed by the exact production output IDs in chunks up to 128 tokens. The full-vocabulary head labeled every row, and the capture saved the five target activations used by DFlash2. To check whether those labels can supervise multi-token drafts, each row was compared with the next token from the original production reply.

| Forced-token label capture | Rows labeled per second | Production continuation tokens matching the label | Windows with 7 consecutive matches | With 15 | With 23 |
|---|---:|---:|---:|---:|---:|
| All 36 tasks | 641.78 | 8,227 / 8,451 | 6,905 | 5,471 | 4,360 |
| 22 passing training tasks | 632.47 | 4,357 / 4,476 | 3,637 | 2,869 | 2,277 |
| 12 held-out tasks | 657.52 | 3,095 / 3,183 | 2,594 | 2,053 | 1,628 |

Rates count all 11,128 prompt and continuation rows and use the native prefill wall time. The overlapping windows use continuation tokens only. These are labels from supplied trajectories. The mismatches measure the difference between the batched labeling path and the live production path, and the window counts do not measure draft acceptance on unseen prompts.

#### Sharing a target prefix between two draft candidates

A native shadow worker captured the projected DFlash2 scores before applying the production confidence cutoff. At each fork it took the runner-up token and rescored its suffix using the alternate predecessor. This reused the original five-layer draft pass. All 36 coding responses matched production in text, token usage and finish reason, and all 31 executable passes were retained. The run recorded 1,970 verifier cycles. Of those, 1,936 had the eight continuation labels required by this replay, including 721 held-out windows. Policy thresholds were selected on 1,029 windows from passing training tasks.

| Replay on 721 held-out windows | Matching proposals | Estimated decode tok/s |
|---|---:|---:|
| Serving linear draft | 2,400 | 172.50 |
| Always replace the final two proposals with two siblings | 2,164 | 159.40 |
| Replace only at the selected confidence thresholds | 2,400 | 172.44 |
| Always add a sibling at the tail when a row is available | 2,442 | 166.36 |
| Add only at the selected confidence thresholds | 2,404 | 172.44 |
| Best tail replacement with advance knowledge of the answer | 2,450 | 175.26 |
| Best single fork anywhere with advance knowledge, same row budget | 2,661 | 186.93 |

The replay kept the original anchor positions, credited a corrective or bonus token after each accepted prefix, and used the training set's median verifier time differences to price added rows. The last two rows use future token labels and measure the room for a better selector under these assumptions. Full-model tree verification would also need branch-aware convolution, attention, and cache commit. The Pi server kept the linear draft.

The Metal 4 DeltaNet recurrence prototype processes an already-convolved trunk once. It computes the sibling predictions across a shared barrier and returns both gated FP16 outputs and both terminal FP32 states. With two batches and all 32 value heads, the native check matched both independent paths bit for bit at every tested width and verified that the input state stayed intact.

| Physical rows including two sibling leaves | Shared recurrence time as % of one linear run at that width | Shared recurrence time as % of two independent paths |
|---:|---:|---:|
| 4 | 113.0% | 54.7% |
| 5 | 111.6% | 53.6% |
| 6 | 112.9% | 53.1% |
| 7 | 110.9% | 52.7% |
| 8 | 110.2% | 52.5% |

Timings use one batch and 32 heads with synthetic activations, three runs of 80 measured Metal 4 submissions per arm and width, and the median ratio of the runs' median GPU times. The independent arm ran both paths in one submission, each with one fewer physical row. Timings cover the recurrence stage only.

| Live Pi check after the restart | Result |
|---|---:|
| Pooled wall decode tok/s | 170.01 |
| Passing tok/s | 134.92 |
| Responses matching the archived text, usage and finish reason | 36/36 |
| Executable checks passed | 31/36 |
| Held-out executable checks passed | 9/12 |

The live worker used the linear draft. The streaming smoke request returned `READY`.

#### Learning embeddings for longer drafts

The M5 Pro generated answers to 48 new Python and JavaScript problems in 12 task families. Forty answers passed their executable checks, including 21 of 24 Python responses and 19 of 24 JavaScript responses. The native capture labeled 8,977 prompt and continuation rows from those answers at 611.82 rows/s. It agreed with 6,152 of 6,247 continuation tokens. Three new families were reserved for validation, and the earlier twelve held-out tasks remained outside training and validation.

The on-device fit used 2,002 windows from passing training tasks, each holding 23 target tokens. It froze all five draft layers and learned a rank-32 adjustment to the mask embeddings based on the current token. A second fit kept the first seven mask embeddings fixed. Training used the packed Q4 draft weights and a 3,349-token catalog drawn from training and a fixed coding vocabulary. The offline replay used up to 224 previous context rows and the same catalog for both the control and the learned masks. Checkpoints were selected on 357 validation windows.

| Offline 23-proposal comparison | Matching prefix tokens on 357 validation windows | Matching tokens beyond the first seven | Matching prefix tokens on 144 held-out windows |
|---|---:|---:|---:|
| Original masks | 1,309 | 194 | 375 |
| Anchor-conditioned adjustment at all positions, best nonzero checkpoint | 1,285 | 175 | — |
| Anchor-conditioned adjustment after the first seven, best validation checkpoint | 1,311 | 196 | 376 |

The objective gave higher weight to positions whose earlier predictions matched the supplied target prefix. The two selected nonzero checkpoints came from training steps 90 and 120 respectively. Both used the unchanged native DFlash2 context and target verifier for the shadow comparison.

The native shadow worker reproduced all 36 production responses and all 31 executable passes. The table compares proposals to the emitted target IDs on 691 held-out windows with 23 available labels. Timing includes generating the position-specific embeddings and scoring proposals with the native projected vocabulary and exact Q4 head.

| Native held-out draft path | Matching prefix tokens | Matches at the 0.4 confidence cutoff | Windows matching at least 15 | Median draft ms | Estimated decode tok/s |
|---|---:|---:|---:|---:|---:|
| Production seven-proposal draft | 2,401 | 2,245 | — | 2.560 | 167.65 |
| Original masks, 15 proposals | 2,858 | 2,616 | 9 | 3.753 | 97.35 |
| Learned masks at every position, 15 proposals | 2,871 | 2,612 | 12 | 3.782 | 97.65 |
| Original masks, 23 proposals | 2,867 | 2,623 | 9 | 4.622 | 67.15 |
| Learned masks at every position, 23 proposals | 2,879 | 2,615 | 12 | 4.650 | 67.35 |
| Learned masks after position seven, 23 proposals | 2,852 | 2,601 | 5 | 4.651 | 66.84 |

None of the drafts matched all 23 tokens. The suffix-only masks left the first seven proposals identical at every compared window. Among the 168 held-out windows where those seven were correct, they matched 451 suffix tokens compared with 466 for the original masks. The wide decode estimates charge 48.993 ms for sixteen target rows or 72.057 ms for twenty-four and credit each matching token before the confidence cutoff. Pi kept the production draft.

#### Recurrent suffix prediction from committed native activations

The M5 Pro generated 144 new Python and JavaScript programs across twelve task families. Each program combined two operations, and each answer was checked on 34 seeded inputs. The trace stored exact token IDs and all five FP32 DFlash2 taps for prompt and committed decode rows. The captured tokens decoded to the returned answer after trimming surrounding whitespace. Entire families were reserved for validation.

| New native capture | Programs passing | Captured rows from passing programs | Reply tokens from passing programs |
|---|---:|---:|---:|
| Training families | 97/108 | 29,672 | 19,191 |
| Validation families | 28/36 | 9,727 | 6,429 |
| All new programs | 125/144 | 39,399 | 25,620 |

A local recurrent draft compressed target taps from layers 28 and 36 and consumed the known anchor and first seven correct proposals. It then predicted eight tokens autoregressively. The new data raised the training set from 7,940 to 16,950 windows. Both training runs used the same 512 original validation windows for checkpoint selection. The original 168 held-out anchors remained outside the training and validation sets.

| Draft after seven known tokens | Matching suffix tokens on 168 held-out anchors | First suffix token matched | All eight matched |
|---|---:|---:|---:|
| Native DFlash2 | 457 | 137 | 9 |
| Recurrent draft, original corpus, 280 steps | 88 | 50 | 0 |
| Recurrent draft, expanded corpus, 280 steps | 81 | 45 | 0 |
| Recurrent draft, original corpus, 1,680 steps | 81 | 46 | 0 |
| Recurrent draft, expanded corpus, 1,680 steps | 93 | 52 | 1 |

The longer fits also raised the vocabulary limit from 1,664 to 2,560 tokens. The best recurrent result still produced about one fifth as many matching suffix tokens as the native draft. Pi uses the serving DFlash2 checkpoint.

#### Fitting Q4 group biases across the five draft layers

The on-device fit adjusted the Q4 affine biases for query, attention output, gate, up and down projections in each DFlash2 layer. The learned offsets folded into the existing packed weights. The target checkpoint, draft tensor shapes and Neural Engine context projections stayed fixed. Width-specific models were selected by matching prefixes on separate validation task families.

A second fit used target score distributions. The native teacher captured the final hidden vector before the language head on 15,048 rows from 62 passing training or validation tasks. Its predictions matched 10,509 of 10,723 archived continuation tokens. The soft-label loss applied where those predictions agreed with the emitted token. The held-out tasks supplied no training examples.

| Native proposal replay on 691 held-out windows | Prefix matches | Matches at the 0.4 cutoff | Windows matching at least 15 |
|---|---:|---:|---:|
| Original 7-proposal draft | 2,401 | 2,245 | — |
| 7 proposals, trained on emitted tokens | 2,426 | 2,228 | — |
| 7 proposals, trained with target scores | 2,426 | 2,280 | — |
| Original 15-proposal draft | 2,858 | 2,616 | 9 |
| 15 proposals, trained on emitted tokens | 2,937 | 2,606 | 11 |
| 15 proposals, trained with target scores | 2,928 | 2,697 | 13 |
| Original 23-proposal draft | 2,867 | 2,623 | 9 |
| 23 proposals, trained on emitted tokens | 2,945 | 2,639 | 15 |

The full shadow run reproduced all 36 production responses and all 31 executable passes. The separate score-trained shadow used the twelve held-out tasks and reproduced all twelve production responses, including their nine passes. Measured wide-verifier costs still favored the seven-proposal profile.

The live trial selected the seven-proposal checkpoint trained on emitted tokens using its validation score. It generated all 36 coding replies through the native target verifier. The score-trained checkpoints above were measured in shadow replay.

| Live coding comparison | Original seven-proposal draft | Selected seven-proposal draft |
|---|---:|---:|
| Pooled wall decode tok/s | 171.46 | 177.22 |
| Passing tok/s | 136.06 | 140.82 |
| Held-out wall decode tok/s | 172.79 | 175.63 |
| Executable checks passed | 31/36 | 31/36 |
| Held-out checks passed | 9/12 | 9/12 |

The same 31 tasks passed in both runs. Thirty-five replies matched in text, token usage and finish reason. The remaining reply changed its implementation and passed both runs. The median per-task wall decode increase among the identical replies was 3.50%.

Pi now serves the selected local checkpoint `models/qwen4_a3b_dflash2_q4_coding_affine.q4m5`. Its projected-vocabulary package retains the tested catalog and binds it to the updated checkpoint digest. After the request-boundary restart, the cold 23,559-token prompt returned the same passing 637-token answer at 147.60 tok/s. The Neural Engine processed 23,552 Engram rows and 2,870 draft-context rows. Streaming and arithmetic smoke checks passed.

The score-trained seven-proposal draft was also tested in a 72-request run, alternating the two drafts in the same worker. Both drafts passed the same 31 of 36 checks, and 35 replies matched. The deployed draft ran at 177.54 pooled decode tok/s and 141.08 passing tok/s. The score-trained draft measured 175.23 and 139.06 respectively. Pi kept the checkpoint trained on emitted tokens.

The local offsets are stored in `models/qwen4_a3b_dflash2_q4_coding_affine_offsets.npz`. The [bias packer](../tools/pack_draft_biases.py) folds an offset array for each selected projection into its FP16 bias fields and rebinds the projected-vocabulary checksum. Exporting from the deployed offsets reproduced both deployed files byte for byte.

A four-layer student omitted the third draft layer, which performed best out of the five single-layer omissions on 401 validation windows. A 500-step fit adjusted the remaining Q4 biases using emitted token labels, the full draft's score distribution and its final hidden vector. At the selected checkpoint, matches through the 0.4 confidence cutoff rose from 955 to 1,111 on validation. The five-layer control matched 1,297. On 783 held-out windows, the fitted student matched 1,472 tokens at the cutoff, compared with 1,701 for the five-layer control. These are offline draft estimates from the same catalog and context projections.

#### Direct block prediction from target activations

A smaller draft used the most recent target activations from layers 28 and 36 plus the current token embedding. A width-384 network predicted all 23 positions in one pass through learned position embeddings and a 3,349-token head. Training used 7,940 windows from passing coding tasks, with 1,419 windows from separate families for checkpoint selection. The held-out replay used the same 691 anchors and target token IDs as the native DFlash2 comparison. Exact native decode activations were available at the preceding position on 370 of those anchors. The other inputs came from the batched label capture.

| Replay | Held-out anchors | Matching prefix tokens | First proposal matched | Four or more matched |
|---|---:|---:|---:|---:|
| Native DFlash2, 23 proposals | 691 | 2,867 | 585 | 322 |
| Direct block with normalized hidden states | 691 | 139 | 108 | 0 |
| Native DFlash2 suffix after seven correct proposals | 168 | 466 | 137 | 60 |
| Direct suffix given the same seven correct proposals | 168 | 28 | 28 | 0 |

The direct block got the first token right on eight of the 106 anchors where DFlash2 missed it. The native Core ML benchmark replayed all 691 inputs with FP16 weights. The package returned indices for 32 padded positions and took a median 0.161 ms including input packing and output handling. In the first 23 positions it matched 15,389 of 15,893 token IDs from the FP32 MLX replay. The CPU-plus-Neural Engine compute plan placed the convolution and argmax operations on the CPU. Aligning the vocabulary to 3,392 channels left the six convolutions on the CPU, and individual input and output projections also preferred the CPU when exported separately. Pi continues to use the original draft and Neural Engine context projection.

Draft-only experiments used held-out Kitani traces. Fitting the draft's final-normalization gains improved training loss, while mean accepted prefix length on 48 anchors from four held-out tasks shifted from 5.583 to 5.563 at width fifteen. A lookahead search over the selector's top sixteen tokens chose its horizon, discount and margin from 84 anchors on separate training tasks. On the 48 held-out anchors, stock accepted 268 total prefix tokens at width fifteen and lookahead accepted 260. An oracle restricted to the same stock candidate lists could accept 386. These offline comparisons used the same emitted target token IDs.

At the first rejected proposal in that width-fifteen reference replay, 38 of 46 target tokens were in the draft head's candidate list. In a separate native width-seven replay with the confidence cutoff removed, 600 of 893 first rejected proposals had the target token in the shortlist head's top sixteen. The native replay covered 1,053 held-out anchors. These counts separate selector misses from tokens missing in the candidate lists.

A rank-32 correction to the last draft MLP down projection was fitted on captured native fifteen-proposal activations. Four passing training tasks selected the training step and scale. The fit used the target's previous token and included the positive target token, the native candidates and hard negatives from an adjacent position. The replay folded input scaling into FP16 correction weights, applied both causal convolution taps, and recomputed the full serving shortlist for each row before running the selector. The recomputed control reproduced 14,863 of 14,880 native proposals across validation and held-out positions. Pi continues to use the original draft.

| Fifteen-proposal replay on 828 held-out anchors | Accepted without confidence cutoff | Accepted at the 0.4 cutoff | Target rows at the cutoff | Anchors accepting all 15 without cutoff |
|---|---:|---:|---:|---:|
| Recorded native control | 2,887 | 2,693 | 5,270 | 6 |
| Recomputed shortlist control | 2,888 | 2,693 | 5,269 | 6 |
| Rank-32 correction | 2,898 | 2,693 | 5,273 | 6 |

A rank-eight correction folded into the draft selector's existing FP16 projection improved the first held-out sample by two accepted tokens. On 33 fully disjoint held-out windows it lost seven. On 192 further anchor positions, including windows with overlapping label ranges, it improved by one. The trials kept the learned weights and scale fixed.

The 36-task trace reconstructed the stock selector width and target acceptance for all 2,304 cycles. A rank-24 nonlinear residual fitted on passing training tasks left the accepted token count unchanged across 1,053 held-out cycles and added two target rows. It only reranked the native candidate lists in evaluation. A separate tree replay reserved some verifier rows for second-choice proposals. It increased emitted tokens by 3.59% across 357 archived fixed-width held-out cycles with the same row budget. On 176 archived cycles using Pi's adaptive width, accepted proposals fell from 502 to 501. The server retains straight-chain verification.

A calibrated width policy estimated each proposal's probability of matching the target and charged time for every additional verifier row. The model and its decision thresholds were selected using training task families. On the twelve held-out tasks, a native A/B run passed six tasks with each policy and raw decode rose from 148.7 to 155.2 tok/s. Across all 36 tasks, stock passed 24 and the candidate passed 23. Three passing stock responses regressed and two failures recovered. Passing output divided by all decode time fell from 88.3 to 82.7 tok/s. The 21 tasks that passed both arms took 28.39 and 24.82 seconds of decode time respectively. The native Pi worker resumed with the stock policy.

On the same 1,053 held-out anchors, a hindsight policy that knew the accepted prefix for each stock draft reached an estimated 177.1 tok/s using median costs fitted by verification width on the training split. Giving the policy perfect proposals at every available width raised the estimate to 262.0 tok/s. These replay estimates hold the anchors and timing model fixed. Reaching 300 tok/s at the current maximum width needs both higher acceptance and lower cycle latency.

The draft LM head was also tested with a heap for top-16 insertion. On the actual Kitani Q4 head and three captured seven-row draft activations, both implementations produced identical candidate IDs and FP32 scores. With the standard 32,768-token shortlist and 128 threadgroups, the isolated shortlist and merge took 336 µs with the existing insertion loop and 346 µs with the heap. The check also covered one and three draft rows, odd shortlist lengths, full vocabulary and tied scores.

Reusing an old draft tail after the target supplies a corrected token also lost acceptance. A paired replay ran a fresh seven-token draft from each corrected position using the same Kitani taps and next-token labels. With a 0.4 cutoff, the reused tail cleared the gate at 44 of 48 held-out positions. It accepted 84 subsequent tokens where the fresh draft accepted 182. At the stricter 0.9 cutoff, the corresponding counts were 57 and 117 across 26 positions. This compares proposal acceptance before native verification costs.

An FP16 draft ran on the same native Kitani target with a newly exported, checksum-matched Neural Engine context graph. The three fresh-code checks all passed, with pooled throughput of 149.6 tok/s in the measured round versus 158.1 on the Q4 draft in the earlier matched suite. Both drafts failed the byte-range task. A twelve-task run with the original hybrid Qwen4 target and the Q4 draft passed ten tasks and delivered 122.0 passing tok/s, including failure time. The Kitani run passed eleven and delivered 124.2 passing tok/s on the same tasks. Pi serves the Kitani target and Q4 draft.

Skipping the first proposed token when its draft probability was below 0.5 increased pooled decode throughput on deduplication, interval merging and SQL ranking from 157.7 to 166.3–166.6 tok/s. The interval response shortened from 560 to 287 decoded tokens and passed in both configurations. On twelve tasks the skip policy also failed the connected-components implementation, which passed on the standard profile. The skip policy reached 111.7 passing tok/s across that suite, compared with 124.2 for the standard profile. Pi keeps the original first-token verification policy.

### MTP replacement for short drafts

The native engine recorded Q4 MTP proposals at the same anchors as DFlash2 on 36 synthetic coding tasks. The target continued generating with its existing DFlash2 policy. Across 2,128 recorded cycles, reconstruction matched the serving width and accepted prefix on every cycle. Twelve tasks from six held-out families contributed 854 cycles.

| Replay on held-out anchors | Emitted tokens including target bonuses | Estimated decode tok/s |
|---|---:|---:|
| Existing DFlash2 proposals | 3,363 | 155.0 |
| DFlash2 with MTP first-token reranking | 3,364 | 154.6 |
| Up to four sequential MTP proposals | 2,611 | 144.5 |

The first-token reranker used MTP scores only when DFlash2's first-token probability was below the threshold selected on training tasks. A native MTP step without its head took a median 0.50 ms wall time. Each of the four sequential proposals, with the shortlist projection, took 0.69–0.71 ms by position median. The DFlash2 draft took a median 2.54 ms on held-out cycles. The replay estimates charge for drafting and use observed target costs by verification width and rejection state. They hold the recorded anchors fixed.

A separate recurrent-state trial fitted one four-by-four map per hidden channel using paired MTP and target streams from passing training tasks. It reduced held-out normalized hidden-state mean squared error from 1.078 to 0.681. The native four-proposal replay accepted 1,680 contiguous proposals with the fitted map, compared with 1,909 without it. With the training-selected confidence cutoff, estimated throughput fell from 144.5 to 138.4 tok/s. Pi uses DFlash2 for fresh generation.

### Fitting the final DFlash2 feed-forward block

The native engine captured final-layer activations for 2,128 draft cycles on 36 coding tasks. The replay reconstructed the serving confidence widths and accepted prefixes. Fits used 5,384 labeled positions from passing training tasks. Coefficient strengths were selected by three-fold validation across training task families, and twelve separate tasks contributed 854 held-out cycles.

The first fit applied a rank-12 change to the final down projection's Q4 affine biases. Two other fits adjusted the two convolution taps after the down projection. One used the target token as the label. The other mixed that label with the target's measured distribution over the seven training candidates. All 5,384 distributions came from real target states on the committed prefix. The tap fits change a single 16 KiB draft tensor and use the existing Metal and Neural Engine execution paths.

| Replay on held-out cycles | Emitted tokens including target bonuses | Target verifier rows | Estimated decode tok/s |
|---|---:|---:|---:|
| Serving DFlash2 draft | 3,363 | 4,658 | 155.0 |
| Fitted Q4 affine biases | 3,363 | 4,660 | 155.0 |
| Fitted taps with target token labels | 3,385 | 4,681 | 155.8 |
| Fitted taps with target score distributions | 3,384 | 4,673 | 155.9 |

These estimates keep the recorded generation positions and candidate lists fixed. They charge for drafting and use native target verification costs by width and rejection state.

| Native coding checks | Serving draft | Target-token fit | Target-score fit |
|---|---:|---:|---:|
| All tasks passed | 25/36 | 23/36 | 26/36 |
| Held-out tasks passed | 7/12 | 6/12 | 6/12 |
| Previously passing tasks that failed | 0 | 3 | 2 |
| Previous failures that passed | 0 | 1 | 3 |

The target-score fit measured 162.6 wall decode tok/s over all 36 tasks, compared with 163.8 for the serving draft. Its passing output rose from 96.1 to 115.7 tokens per second of total suite decode time. This metric counts the full lengths of passing responses. It passed the previously failing stream merge, server assignment and date difference tasks. The leaf-path and exact-tag tasks regressed. Pi resumed service with the original draft.

### Full-vocabulary projection during verification

On M5, running the existing eight-row Q4 output projection is faster for five to seven verifier rows. The projection uses the verifier's eight-row scratch allocation. Argmax reduction reads only the requested rows. In an isolated test on the full Kitani vocabulary, the live rows had bit-identical partial scores, winning token IDs and nonfinite flags. The native test also fills the extra input rows with NaNs and checks that the live rows remain bit-identical.

| Live verifier rows | Matching-width projection and merge | Eight-row projection and live-row merge |
|---|---:|---:|
| 5 | 2.607 ms | 2.230 ms |
| 6 | 3.069 ms | 2.234 ms |
| 7 | 2.328 ms | 2.230 ms |

Each value is the median of the per-batch GPU medians on held-out native activations. Each width covered two or three recorded batches with 20 timed runs per batch.

| Matched native coding run | Matching-width projection | Eight-row projection for widths 5–7 |
|---|---:|---:|
| All 36 tasks, wall decode tok/s | 162.2 | 163.8 |
| All 36 tasks, GPU decode tok/s | 171.8 | 172.8 |
| 12 held-out tasks, wall decode tok/s | 157.3 | 158.2 |
| 25 passing tasks, wall decode tok/s | 167.7 | 169.7 |
| Passing coding tasks | 25/36 | 25/36 |

Each task ran once per configuration on the same Pi profile. All 36 responses matched in text, decoded length and finish reason. The updated build passed 93 native checks and 40 Python tests.

The cold 23,559-token interval-merging request completed at 1,007.4 prefill tok/s and 147.3 decode tok/s. Its 770-token answer matched the previous release and passed its executable check. The Neural Engine processed 23,552 Engram rows and 3,088 draft-context rows.

A second experiment screened vocabulary rows using the high three bits from each Q4 code. It evaluated the approximate winner with the original Q4 weights, then used conservative group bounds to decide which other rows could beat it. On 158 held-out activations, the approximate winner alone agreed with the Q4 winner 153 times. Group bounds retained a median of eight exact candidates per activation and retained the Q4 winner on every replayed activation. The full Metal pipeline matched the native winner on all 87 GPU-tested rows. At six verifier rows, it took a median 2.99 ms with the original Q4 rescoring pass. At eight rows it took 3.15 ms. The serving engine keeps the direct Q4 projection.

#### Packing full-vocabulary verifier activations

The native verifier transposes its FP32 head input into contiguous SIMD loads. The kernel projects two vocabulary rows per SIMD group and merges all live verifier rows after one threadgroup synchronization. The packed input reuses scratch from the completed attention and hyperconnection stages. Weight storage, dequantization, accumulation order within each output score, and NaN handling are preserved.

| Live verifier rows | Prior GPU ms | Packed GPU ms |
|---:|---:|---:|
| 2 | 1.327 | 1.075 |
| 4 | 2.132 | 1.381 |
| 5 | 2.220 | 1.698 |
| 6 | 2.220 | 1.573 |
| 7 | 2.220 | 1.768 |
| 8 | 2.220 | 1.970 |

The timings include projection and merge, and the packed timing includes the transpose. For widths five through seven, the prior column uses the isolated eight-row median, which reflects the padding used by the previous server. All 87 rows from 15 recorded activation batches selected the same tokens and nonfinite flags. The native regression also checked bit-identical winning scores, an odd vocabulary size and per-token NaN isolation at widths two through eight.

A separate Metal 4 matrix-accelerator experiment repacked the Q4 codes for native INT4 tensor views and applied the original per-block affine values after each 64-element reduction. It matched the 87 recorded winners. The eight-row median was 11.376 ms versus 2.233 ms for the paired scalar control, including conversion and merge. The serving engine uses the packed FP32 scalar projection.

| Paired 36-task live run | Serving vocabulary projection | Packed vocabulary projection |
|---|---:|---:|
| Pooled wall decode tok/s | 177.68 | 180.84 |
| Pooled GPU decode tok/s | 187.57 | 190.80 |
| Passing tok/s | 141.00 | 143.51 |
| Held-out wall decode tok/s | 175.37 | 178.71 |
| Executable coding checks passed | 31/36 | 31/36 |
| Held-out checks passed | 9/12 | 9/12 |

All 36 replies matched in text, token usage and finish reason. The packed projection ran on all 1,973 recorded verifier cycles. The paired wall-throughput change was +1.78%, with a task-bootstrap 95% interval of +1.47% to +2.07%.

The request-boundary restart passed the cold 23,559-token check. The identical 637-token reply decoded at 146.39 tok/s. The Neural Engine processed 23,552 Engram rows and 2,840 draft-context rows.

### MoE arithmetic across verifier widths

A native diagnostic replayed 27 fixed token prefixes from five synthetic coding tasks. At each prefix the verifier consumed the same first two tokens at widths two, four, six and eight. Repeating width two after the other trials produced bit-identical stage captures for both rows. The 54 first-two-row next-token predictions agreed across the tested variants. The first FP32 difference between scalar widths two and eight appeared at layer-zero MoE in 49 of 54 comparisons. Recomputing router scores from the captured inputs showed a different top-eight expert set later in the network for 23 of the 54 rows. At width eight, toggling the matrix DeltaNet projection changed layer-zero attention. Toggling the partitioned MPP QSA path first changed the attention output at layer three on the prefixes where that path was eligible.

The batched Q3 gate and up projections now use the same dequantization and FP32 accumulation whether an expert serves one token or several. The singleton path unrolls its four packed-word operations. In isolated tests with Kitani weights from three layers, routed activation values matched the new single-token reference bit for bit at widths two, four, six, seven and eight. At width eight with routes sampled from 64 experts, median GPU time across the three layers fell from 189 to 163 µs. With routes sampled from 24 experts, the medians were 140 and 141 µs. The alternative that extended the old singleton's separate affine FP32 path preserved its bits but ran slower.

The native A/B comparison used Kitani with the Q4 DFlash2 draft, a 0.4 confidence cutoff, the 128-row prompt-copy profile and both Neural Engine packages. Each task ran once per kernel at temperature zero with reasoning disabled and a 768-token output cap. The 36 synthetic tasks span Python, JavaScript and SQLite. The 12 held-out tasks use separate task families.

| Workload | Previous kernel, passed | Current kernel, passed | Previous wall decode tok/s | Current wall decode tok/s |
|---|---:|---:|---:|---:|
| All coding tasks | 24/36 | 25/36 | 154.5 | 161.2 |
| Training task families | 18/24 | 18/24 | 159.3 | 164.3 |
| Held-out task families | 6/12 | 7/12 | 148.7 | 156.5 |
| Tasks passing on both kernels | 24/24 | 24/24 | 157.8 | 167.1 |

The held-out leaf-path task began passing. Nine of the 36 responses were text-identical. The 24 tasks that passed on both kernels took 32.95 and 29.44 seconds of total decode time respectively. Across the full suite, passing response tokens divided by all decode time rose from 88.3 to 94.6 tok/s.

The native regression reproduced the mismatch with the previous shader and passed with the new shader. The current build passed all 92 native checks. The live comparison used the same prompts in one previous-kernel round and two current-kernel rounds.

| Live task | Previous wall decode tok/s | Current round 1 | Current round 2 | Current executable checks |
|---|---:|---:|---:|---:|
| Python deduplication | 143.4 | 143.2 | 148.5 | 2/2 passed |
| Interval merging | 162.6 | 150.6 | 149.6 | 2/2 passed |
| SQLite dense ranking | 173.2 | 176.3 | 177.7 | 2/2 passed |
| Three fresh tasks pooled | 159.4 | 151.6 | 152.2 | 6/6 passed |
| Tokenizer edit with prompt copying | 320.2 | 330.5 | 338.9 | 2/2 passed |

The 23,559-token interval-merging prompt completed its cold prefill with 23,552 Engram rows and 2,815 draft-context rows processed on the Neural Engine. At a 768-token output cap, the response ended before the closing fence of its second example block. The implementation in its first code block passed its executable checks. Replaying the exact prompt with a larger cap reused the prompt cache, returned identical text through the cap, and stopped normally at 770 tokens.

### Compact routed-expert weights

A sample of 48 gate/up and 48 down expert matrices from eight Kitani layers measured median three-bit code entropies of 2.65 and 2.67 bits. A lossless layout stored the low bits and a bitmap for four-value groups containing an outer code. With the original FP16 scale and bias and a per-row offset, its estimated median sizes were 96.8% of the original gate/up size and 98.6% of the down size.

A separate four-code palette used two-bit indices with its own palette per 64 weights. The down format occupied 176 bytes per row, compared with 224 bytes for Q3. The calibration captured routed activations and weights at 324 native coding positions. It fitted palettes using 115 positions from passing training tasks and ranked layers by the RMS perturbation to the routed down output. For the 12 selected layers, the weighted fit reached a median held-out RMS error of 0.00935 across layers, compared with 0.00940 for a weight-only fit. The held-out split contributed 138 positions.

| Native 36-task coding comparison | Serving Q3 experts | Four-code down palette in 12 layers |
|---|---:|---:|
| All tasks, passing | 25/36 | 24/36 |
| Held-out tasks, passing | 7/12 | 7/12 |
| All tasks, wall decode tok/s | 163.8 | 158.2 |
| Passing response tokens per second of total suite decode time | 96.1 | 85.7 |

Seven previously passing tasks failed and six previous failures recovered. The candidate stored its four-code weights in the existing Q3 layout for this test, so these generation times measure the effect of changed output and proposal acceptance with the same weight traffic. The isolated 176-byte Metal decoder produced bit-identical outputs to Q3 containing the same four-code weights. Across two runs, the lookup-table decoder took a median 183 µs at four verifier rows and 250 µs at eight, compared with 128 and 219 µs for Q3 in its paired run. The register-only decoder also took longer. Pi resumed service with the original Q3 checkpoint.

### Pi conversation replay

Three short requests displaced conversations of 45,500, 46,180 and 47,424 tokens. Rebuilding their native state took 68.0, 70.0 and 71.2 seconds. The native server can now retain a conversation of at least 16,384 tokens while serving an independent prompt of up to 2,048 tokens. The temporary sequence shares the loaded weights, needs at most 8,192 prompt and generation slots combined, and must fit the device’s remaining recommended working set. The request statistics field `context_parked` records when this happens. A fixture restored the long sequence, prefix checkpoints, sampler and pending ANE state.

Pi retrieved an exact checksum from a 22,072-token prompt in 23.45 seconds, including client startup and cold prefill at 959 tokens/s. The worker reported 21,949 Engram projection rows and 2,493 draft context rows on the Neural Engine. An independent 27-token arithmetic request answered correctly with `context_parked=1`. Replaying the long request through Pi then returned the same checksum in 0.45 seconds with zero new prompt tokens.

Pi parses tool arguments and serializes them again with JavaScript’s `JSON.stringify`. A replay fixture with the project tokenizer matched 17 of 1,263 previous token IDs before canonicalizing the argument JSON. With canonicalization it matched all 1,263 and added 15 tokens. The HTTP adapter also caches encoded ChatML turns. In a synthetic 88,561-token tool conversation, median warm prompt encoding time fell from 13.2 ms to 1.0 ms over four requests. The token IDs were identical. The first request took 13.5 ms before caching and 17.8 ms with caching.

In a live Pi tool loop, the same call and identical result recurred at least 38 times. Copied tokens from these turns do not count toward fresh coding throughput. After three consecutive identical tool rounds, the updated formatter includes the observed count after the tool result. A changed call, result or user turn resets the count. Regression tests cover the formatter. Its effect on the model’s next action still needs a generation test.

The native worker accepts a per-request cancellation signal from the HTTP server. It checks after prompt chunks and speculative decode steps, then releases the worker for the next request. A serving fixture cancelled both during prefill and during decode. In both cases a parked 16,384-token conversation resumed by processing one new token. A live test reset a streaming connection during a 3,000-line prefill. The same worker answered the next request correctly 1.42 seconds after disconnect.

A Pi design request exhausted its 16,384-token output limit. The native guard stopped the initial reasoning, then the HTTP adapter fed the stalled reasoning back to the model. Its visible answer contained 687 paragraphs with only 63 distinct paragraphs. The guard now also checks for recurring short phrases across separated sentences and paragraphs. Recovery gives the original task and tool results to the model with a direct-answer instruction. The adapter omits the stalled block and temporary instruction when Pi replays that turn.

The recorded session was reconstructed locally. The five historical prompt counts and the four earlier completion counts matched the archive. Pi had discarded some raw tool-call whitespace. On the native endpoint, the 29,838-token reconstruction stopped after 942 completion tokens with 203 decoded tokens in the answer pass. A 29,849-token rendering also stopped, after 998 completion tokens with 219 decoded tokens in its answer pass. Each answer clarified the website scope in four distinct paragraphs. The first attempt at recovery, which used an empty closed reasoning block alone, had still exhausted 16,384 tokens on the second rendering. The final instruction required reprocessing about 21,300 prompt tokens on each request.

The native worker now saves the existing prefill boundary before the assistant header on long reasoning requests. A compatible recovery can restore that boundary and run only the changed suffix. For the two website inputs, recovery prefill fell from 21,302 to 310 tokens and from 21,313 to 321 tokens. Total request times fell from 61.23 to 39.78 seconds and from 53.71 to 31.67 seconds. Both streamed answers, reasoning text and completion counts matched their preceding runs. The snapshot including the DFlash2 ring and cached token IDs occupied 82.6 MiB of host memory in this test.

After the recovery change, all four coding answers matched the preceding build and passed their executable tests. The three fresh-code tasks pooled to 145.0 decode tok/s in one run per task. The tokenizer edit reached 308.6 tok/s. A 96-token arithmetic request with reasoning enabled returned the correct JSON value within 88 tokens but wrapped it in a Markdown fence.

After deploying both the selector and cancellation changes, one request per task passed the Python deduplication, interval merger, SQLite ranking and tokenizer-offset checks. Decode rates were 135.7, 142.9, 149.7 and 303.9 tok/s respectively. The first three tasks pooled to 142.1 tok/s. Pi returned the correct answer to 17 × 23 but included an equation and Markdown despite a request for three digits only.

### Vectorized DFlash2 candidate scoring

The selector computes 16 dot products of length 256 per proposal. The NEON path transposes small blocks of FP16 values, converts them to FP32 and evaluates four candidates per vector. It keeps the scalar multiply and addition order within each score. Cached rows can evict one another during a single lookup batch, so the selector reads the original mapping for an evicted token. The loader now requests random access for the CPU codebooks. Previously it requested read-ahead for the entire mapped suffix.

| M5 Pro host measurement | Scalar | NEON |
|---|---:|---:|
| Median microseconds per 16 candidates | 1.433 | 0.469 |
| Candidate rows per round | 262,144 | 262,144 |
| Alternating rounds | 12 | 12 |

The synthetic comparison used a 32,768-row table, a 16,384-row cache, a fixed query, seed 42 and 16,384 groups of 16 tokens. Nine out of ten token draws used the first 1,024 rows. Each pair had the same aggregate score. The median paired ratio was 3.11×. A separate native test compares FP32 scores bit for bit against the scalar loop with collisions and duplicate IDs. These times cover only the selector dot products and lookups. Actual page faults, target verification and acceptance can dominate wall throughput.

### Optional clipping during packing

Both packers can test 16 symmetric ranges from 100% down to 80% in steps of 1⅓ percentage points. Each candidate uses the actual stored FP16 scale and bias before rounding codes and computing the sum of squared errors. The original range wins ties. Q3 conversion counts the frequencies of just 16 possible source nibbles. The Q4 packer processes batches of 64 projection rows to bound temporary memory. This adds offline work and leaves the runtime layout unchanged.

| Input and measurement | Min–max | Best of 16 | Coverage |
|---|---:|---:|---|
| Synthetic Q4 → Q3, sum of squared errors | 74.7464 | 51.4044 | 2,048 groups, including negative and vanishing scales |
| Local MLX Q4 → Q3, mean squared error per weight | 2.72890 × 10⁻⁵ | 1.95116 × 10⁻⁵ | 61,440 groups, 3,932,160 weights |
| BF16 → Q4, per-group regression | Baseline | No group worse | 65 rows × 2 groups, including a constant and a subnormal range |

For the MLX measurement, take the first 4,096 groups from each of the gate, up and down expert tensors in layers 0, 10, 20, 30 and 39 of `Qwen4-35B-A3B-4bit-text`. Reconstruct the source values from their nibbles and BF16 affine parameters. Decode each emitted 28-byte Q3 block from its six packed words and two half-precision parameters. Error fell for 61,438 groups, tied for two and rose for none. The relative reduction was 28.50%. This compares to the decoded Q4 inputs. It does not measure error against original BF16 expert weights or predict SQLite correctness.

Run `make test-q3-clipping` and `python3 -m unittest discover -s tests -p test_kitani_pack.py` with NumPy for the synthetic checks. The standard Kitani hybrid uses already-packed 3-bit experts. Neither experimental switch changes the deployed checkpoint.

### Preparing cached Metal pipelines

For the compilation change in `0e53a3a`, two standalone executables requested the same 135 entry points from all six shader files on the M5 Pro. Each process initialized a runtime before the clock began. The measurements time `compile_shaders` alone with warm system compiler caches. The order of the two executables reversed each round. The two variants shared the preceding shader sources.

| Setup | Rounds | Median ms | Minimum ms | Maximum ms |
|---|---:|---:|---:|---:|
| Serial | 12 | 25.78 | 23.90 | 69.04 |
| Up to four simultaneous tasks | 12 | 11.81 | 10.70 | 21.13 |

Median paired reduction was 55.12%. This comparison does not estimate a first launch with an empty compiler cache. The runtime tries the ICB-enabled pipeline first, retaining the previous fallback when unsupported. `build/test-metal-compile` introduces two simultaneous shader errors, checks which file is reported, tests duplicate and missing names, and verifies that only a successful retry advances the handle sequence. It also exercises shared Q4 and sigmoid helpers through a Metal dispatch.

### Audit release on the M5 Pro

The native worker ran the Kitani hybrid pack, fitted Q4 draft, matching screen, Q4 KV and both Neural Engine projections with the settings of `--profile fast`. The final run used the standard adapter on port 8080 after a cold start. Each of the 36 requests had a new prompt. Decoding includes draft generation, rejection and rollback. It excludes prefill, time queued, compilation and the time to execute the answer checks. Passing throughput counts only passed output tokens in the numerator and charges all decode time.

| Run or subset | Checks | Tokens | Wall s | GPU s | Wall tok/s | Passing tok/s | GPU tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference `17758c6` | 31/36 | 8,415 | 46.72 | 42.95 | 180.12 | 142.94 | 195.92 |
| Parked `e152353` | 31/36 | 8,415 | 50.95 | 45.67 | 165.15 | 131.06 | 184.27 |
| Fresh `9b6ad69` | 31/36 | 8,415 | 47.78 | 43.86 | 176.12 | 139.76 | 191.85 |
| Fresh held-out subset | 9/12 | 3,171 | 18.18 | 16.73 | 174.44 | 122.35 | 189.51 |
| Fresh Python | 11/12 | 3,624 | 22.01 | 20.30 | 164.64 | 132.43 | 178.55 |
| Fresh JavaScript | 12/12 | 3,029 | 15.64 | 14.27 | 193.72 | 193.72 | 212.32 |
| Fresh SQLite | 8/12 | 1,762 | 10.13 | 9.30 | 173.90 | 72.44 | 189.46 |

The [fresh run](reference/audit-9b6ad69.csv) and [parked run](reference/parked-e152353.csv) matched every [reference](reference/experts-17758c6.csv) digest, length, finish reason and verdict. Fresh wall throughput fell 2.22% from the reference. Of the additional 1.06 seconds, 0.91 seconds were measured on the GPU. This is a comparison across sessions. It cannot establish the causal effect of any single optimization. At the measured token count, 300 tok/s requires 28.05 seconds of decode. Measured GPU time alone exceeded that by 15.81 seconds.

The parked run used the earlier engine at `e152353` with client traffic between tasks. Each short prompt had its own temporary sequence. A local driver waited for a gap in traffic before dispatching each task, then used the tracked request, checker and timing validation. Two ambiguous captures were discarded and repeated. All 36 retained requests had one matching timing line and `context_parked=1`. This tests conversation isolation under load. The parked timings include a different cache and scheduling environment, so they should not be used as a performance control.

```sh
python3 -B tools/coding_suite/bench.py --csv docs/reference/audit-9b6ad69.csv --compare docs/reference/experts-17758c6.csv
python3 -B tools/coding_suite/bench.py --csv docs/reference/parked-e152353.csv --compare docs/reference/experts-17758c6.csv
```

### Joint DFlash2 selector and final layer fit

**Keep the existing fitted draft.** The new fit reduced validation loss, but it needed 18 extra verification cycles on fresh coding tasks. The observed 0.20% wall throughput difference is too small to establish a benefit.

The [offline tools and recipe](../tools/draft_distill/README.md) at `8f0e319` collect teacher states from the native Metal engine and fit all three selector tensors together with a rank-eight update to the fifth MLP down projection. The input factors tie 64 adjacent columns so the packer can merge the update into Q4 group biases. The inference path, target weights, shortlist, screen payload, Neural Engine packages and number of proposals are unchanged. No training callbacks are compiled into the standard worker.

#### Training and validation

The new [80 prompts](../tools/draft_distill/prompts.tsv) cover Python, JavaScript, SQLite and general writing. Each group supplied 16 fitting prompts and four validation prompts. Neither partition uses the 36 coding benchmark tasks. Both variants start from the [earlier fitted draft](#fitting-q4-group-biases-across-the-five-draft-layers), so the experiment measures the incremental effect of this new fit. Thirteen responses hit the 288-token collection limit. No answer quality filter was applied.

The target teacher uses the captured final hidden state and the exact packed Kitani language head. Its conditional distribution covers the 16 draft candidates and the target's top token if missing. The reconstructed winner matched the native full-vocabulary argmax on 11,670 causal rows. The loss is the mean KL divergence from this restricted teacher to the student, in nats. It cannot estimate the probability mass outside that set. Training used 9,131 rows and validation used 2,539. Predictions in replay always select from the original 16, following the draft's previous guess even if wrong. All 3,574 baseline cycles matched both the native proposal lengths and accepted lengths.

| Validation, 705 recorded cycles | KL at unit temperature | Accepted | Proposed | Emitted per cycle |
|---|---:|---:|---:|---:|
| Starting draft | 0.727934 | 1,954 | 2,629 | 3.7716 |
| Epoch 1 | 0.653885 | 1,958 | 2,621 | 3.7773 |
| Epoch 2 | 0.623408 | 1,950 | 2,621 | 3.7660 |
| Epoch 3 | 0.626851 | 1,938 | 2,623 | 3.7489 |
| Epoch 4 | 0.638410 | 1,917 | 2,605 | 3.7191 |
| Sharpened teacher at 0.7, epoch 1 | 0.657600 | 1,958 | 2,630 | 3.7773 |
| Sharpened teacher at 0.7, epoch 2 | 0.626195 | 1,950 | 2,624 | 3.7660 |
| Sharpened teacher at 0.7, epoch 3 | 0.630478 | 1,942 | 2,634 | 3.7546 |
| Sharpened teacher at 0.7, epoch 4 | 0.644436 | 1,917 | 2,623 | 3.7191 |

The two first epochs tied on accepted tokens. The unit-temperature fit needed nine fewer proposals and had lower loss. We selected it before measuring fresh coding requests. It changed 2,355 predecessor rows, 16,627 successor rows, the hidden projection and 191,135 group biases. Refitting and repacking from the same records produced byte-identical draft and screen files with Python 3.12 and NumPy 2.5.3.

#### Fresh coding results

One control run followed by one candidate run on the same 24 GiB M5 Pro with separate native worker launches. Both used the [Pi coding flags](../tools/coding_suite/README.md#measure-the-running-profile) with seven proposals, threshold 0.45 and both Neural Engine packages. Each processed 2,677 new prompt tokens and decoded 8,415 tokens. Decode rates exclude prefill. All 36 reply digests, token counts, finish reasons and executable verdicts matched the [strict release](reference/strict-fe673c3.csv).

| Native worker | Checks | Held out | Wall s | GPU s | Wall tok/s | GPU tok/s | Passing tok/s | Held-out wall tok/s | Cycles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Existing draft](reference/draft-distill-control.csv) | 31/36 | 9/12 | 46.60 | 43.21 | 180.59 | 194.76 | 143.31 | 178.70 | 1,973 |
| [New fit](reference/draft-distill-trial.csv) | 31/36 | 9/12 | 46.51 | 43.47 | 180.95 | 193.58 | 143.60 | 179.44 | 1,991 |

The fitted draft shortened decode by 91 ms overall while adding about 263 ms of GPU execution. Time outside measured GPU work fell by about 354 ms. The paired task bootstrap gives a 95% interval of −1.10% to +1.61% for wall throughput change (20,000 resamples of 36 paired tasks using NumPy default RNG seed 2407). That interval does not measure run-order or thermal effects. One run per variant cannot separate those effects from the change in weights.

Each task had exactly one integer cycle count consistent with its decoded token count and the two-decimal native mean. Seven tasks took fewer cycles, 16 were unchanged and 13 needed more. Python went from 960 to 967 cycles, JavaScript from 602 to 603 and SQLite from 411 to 421. Held-out tasks alone went from 742 to 753. The acceptance advantage on fixed validation prefixes did not transfer to the live coding workload.

#### Two choices at a confidence cut

We also replayed the proposed branch rule on the starting draft. When cumulative confidence first drops below 0.45 after one to four proposals, the rule tests whether the best candidate has probability below 0.65 and the top two together exceed 0.85. It decides before the verifier reveals the correct prefix. The table separates branches that would have been computed from those that could still be useful.

| Recorded windows | Cycles | Rule fires | Entire earlier prefix correct | First choice matches | Second choice matches |
|---|---:|---:|---:|---:|---:|
| Fitting prompts | 2,869 | 215 | 83 | 35 | 26 |
| Validation prompts | 705 | 58 | 26 | 9 | 11 |
| Total | 3,574 | 273 | 109 | 44 | 37 |

The second choice covered 11 more next tokens across 705 validation cycles than extending the first branch alone. The normal verifier already emits the target correction or bonus. Matching that token with a proposal saves time only if subsequent work can advance the committed state. A live implementation still needs independent causal state for siblings and a measured benefit after including the 32 validation forks whose earlier prefix failed. No branch kernel ran in these two fresh coding measurements.

### Mixed expert precision on real weights

The [calibration procedure](https://github.com/mhudecheck/qwen4_a3b_mac/blob/f177a31ae9873ba66ef4a7e094c2f8908a20a73b/tools/precision/README.md) uses three coding prefixes independent of the release tasks. The mixed checkpoint uses 21 Q4, six Q3 and 13 Q2 layers with rotated down projections. The direct checkpoint uses Q4 at layers 2, 3 and 4 and keeps the original MLX3 experts elsewhere. All runs used the same 34 Kitani projections, draft, sampling settings, input order, 768-token cap and executable tests. Each run processed all 2,677 input tokens afresh. Start conditions and system load varied. Every run used the same prompt order. Compare the results as individual observations.

| Worker and weights | Python | JS | SQLite | All | Held out | Wall tok/s | GPU tok/s | Passing tok/s | Held-out wall tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [`94bfd76` regular](reference/precision-control.csv) | 11 | 12 | 8 | 31/36 | 9/12 | 173.60 | 190.19 | 137.77 | 171.48 |
| [`94bfd76` mixed](reference/precision-mixed.csv) | 7 | 11 | 6 | 24/36 | 7/12 | 135.86 | 147.19 | 67.89 | 123.65 |
| [`94bfd76` direct](reference/precision-direct.csv) | 9 | 12 | 8 | 29/36 | 9/12 | 160.47 | 175.73 | 117.61 | 162.75 |
| [`774b397` mixed, grouped Q2](reference/precision-grouped.csv) | 9 | 11 | 7 | 27/36 | 7/12 | 138.86 | 149.12 | 81.55 | 133.19 |
| [`774b397` regular](reference/precision-release.csv) | 11 | 12 | 8 | 31/36 | 9/12 | 144.96 | 153.68 | 115.04 | 143.57 |
| [`774b397` regular repeat](reference/precision-repeat.csv) | 11 | 12 | 8 | 31/36 | 9/12 | 162.13 | 173.51 | 128.67 | 164.90 |
| [`823dcb9` previous engine, first](reference/precision-prior1.csv) | 11 | 12 | 8 | 31/36 | 9/12 | 170.55 | 184.22 | 135.35 | 168.39 |
| [`823dcb9` previous engine, second](reference/precision-prior2.csv) | 11 | 12 | 8 | 31/36 | 9/12 | 169.64 | 183.89 | 134.62 | 167.05 |
| [`774b397` experimental engine, last trial](reference/precision-final.csv) | 11 | 12 | 8 | 31/36 | 9/12 | 151.43 | 170.33 | 120.17 | 144.96 |
| [`36f0864` production](reference/precision-production.csv) | 11 | 12 | 8 | 31/36 | 9/12 | 145.75 | 157.39 | 115.66 | 149.82 |

| Run | Decoded | Cycles | Tokens/cycle | Decode s | GPU s | Prefill tok/s | Prefill excluding first | Capped answers | Identical to control |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Regular control | 8,415 | 1,973 | 4.27 | 48.47 | 44.24 | 284.61 | 366.05 | 0 | 36 |
| Mixed | 9,178 | 2,387 | 3.84 | 67.55 | 62.35 | 286.51 | 285.76 | 3 | 1 |
| Direct | 10,050 | 2,606 | 3.86 | 62.63 | 57.19 | 362.47 | 362.74 | 1 | 2 |
| Mixed, grouped Q2 | 9,237 | 2,379 | 3.88 | 66.52 | 61.94 | 328.18 | 328.23 | 3 | 1 |
| Regular release | 8,415 | 1,973 | 4.27 | 58.05 | 54.76 | 340.52 | 339.95 | 0 | 36 |
| Regular repeat | 8,415 | 1,973 | 4.27 | 51.90 | 48.50 | 328.65 | 358.15 | 0 | 36 |
| Previous engine, first | 8,415 | 1,973 | 4.27 | 49.34 | 45.68 | 371.99 | 372.31 | 0 | 36 |
| Previous engine, second | 8,415 | 1,973 | 4.27 | 49.61 | 45.76 | 342.23 | 341.89 | 0 | 36 |
| Experimental engine, last trial | 8,415 | 1,973 | 4.27 | 55.57 | 49.40 | 296.61 | 295.64 | 0 | 36 |
| Production | 8,415 | 1,973 | 4.27 | 57.74 | 53.47 | 334.86 | 335.13 | 0 | 36 |

Each task had exactly one integer cycle count consistent with the native tokens per cycle rounded to two decimals. Pool tokens and cycles separately. Prefill throughput divides summed new tokens by summed prefill seconds reconstructed from the rounded rates. The first control prefill ran at 26.59 tok/s, which is why the table also shows the 35 subsequent requests. Timing columns exclude model load and validation. Decode rates exclude prompt processing. No loop guard triggered. A capped reply includes 767 timed decode tokens and counts as a failure.

Grouped Q2 prefill was faster on 25 of 36 prompts. Its pooled prefill rate rose 14.54%. The two runs used the same checkpoint. Changing the arithmetic changed 27 reply digests and recovered three tasks. The held-out result stayed at 7/12. The measured decode rates include work on different output sequences, so they cannot isolate a kernel speedup. The regular profile uses Q3 for all routed experts and bypasses grouped Q2. [Review and release decision](../wiki.md#real-checkpoint-trials-and-release-decision)

Recompute a table with `python3 -B tools/coding_suite/bench.py --csv docs/reference/precision-mixed.csv`. To audit the restored worker, use `--csv docs/reference/precision-production.csv --compare docs/reference/draft-distill-control.csv`. The checker compares reply hashes, token counts, stop reasons and verdicts.

The initial 144.96 tok/s run prompted a second check. The same worker reached 162.13 tok/s on repeat. A clean rebuild of the prior engine at `823dcb9` matched the saved executable byte for byte. It reached 170.55 and 169.64 tok/s in two full runs. After switching back at an idle boundary, the updated engine reached 151.43 tok/s. Every one of these five runs emitted the same 8,415 tokens in 1,973 cycles with identical replies and verdicts. The first fixed-prompt Pi check on the experimental worker passed all three tasks. A later check missed the exact integer format once and passed on immediate retry.

Pooling the repeat and restored runs on either side of the two previous-engine runs gives 156.60 wall tok/s for the update and 170.09 for the previous build (-7.93%). The initial slow run is reported separately. Including it gives 152.52 wall tok/s across the three updated runs. The first two measurements on the same updated worker differed by 17.17 tok/s. Their GPU time fell from 54.76 to 48.50 seconds while time outside measured GPU work remained near 3.4 seconds. Power checks reported AC power and no recorded thermal warning. These sequential runs do not establish a cause for the variation or a production decode speedup. The earlier 182.41 tok/s run remains the fastest measured on this suite.

The two previous-engine runs both outpaced all three full runs of the grouped build on identical weights. Pi therefore returned to the production engine at `36f0864` with the original Kitani hybrid. Its executable matched the clean `823dcb9` build byte for byte. The production changes are limited to the adapter, tests and benchmark capture. The [experimental engine, packer and profiler](https://github.com/mhudecheck/qwen4_a3b_mac/tree/perf/sota-integration) remain available separately. The fresh production check reached 145.75 wall tok/s and 157.39 GPU tok/s, with 31/36 and 9/12 held out. All 36 replies, lengths, stop reasons and verdicts matched the previous release. Counting all three runs of each binary gives 161.12 wall tok/s for production and 152.52 for the grouped experiment. The same production executable ranged from 145.75 to 170.55 tok/s. That variation makes it hard to isolate the effect of the engine revision.

### Host accounting and direct BF16 calibration

The [full review](../wiki.md#throughput-review-and-next-experiments) describes the comparisons on the M5 Pro. Each row timed 36 separate requests to one native worker. The two memory controls used identical unpacked kernels. Only the reserved copy changed. The remaining two rows change either layer 0 or the system prompt.

| Trial | Pass | Held out | Decoded | Wall s | GPU s | Wall tok/s | GPU tok/s | Passing tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Packed with timing, first](reference/host-timing-a.csv) | 31 | 9 | 8,415 | 47.03 | 43.72 | 178.93 | 192.47 | 141.99 |
| [Packed with timing, repeat](reference/host-timing-b.csv) | 31 | 9 | 8,415 | 47.78 | 44.15 | 176.11 | 190.58 | 139.76 |
| [Unpacked, allocation retained](reference/delta-reserve.csv) | 31 | 9 | 8,415 | 47.29 | 44.01 | 177.94 | 191.22 | 141.21 |
| [Unpacked, allocation omitted](reference/delta-off.csv) | 31 | 9 | 8,415 | 47.20 | 44.24 | 178.29 | 190.23 | 141.49 |
| [Direct BF16 to Q3 at layer 0](reference/precision-bf16-layer0.csv) | 23 | 8 | 9,671 | 54.77 | 51.67 | 176.58 | 187.17 | 87.18 |
| [Extra system instruction](reference/code-only-prompt.csv) | 24 | 8 | 5,662 | 33.44 | 31.22 | 169.32 | 181.34 | 114.99 |

The [one-block stop](reference/fence-stop.csv) passed 32/36 and 9/12 held out with 7,454 reported completion tokens. This opt-in policy can cancel generation before a native timing record is available. Its 56.75 seconds measure client time and include prefill. [Reproduction steps and timing definitions](../tools/coding_suite/README.md#measuring-host-time)

The separate [Q2 kernel timings](reference/q2-paired.csv) cover the down projection at widths 2–8 with no FWHT. They exclude gate/up, attention, drafting and rollback. The deployed profile uses Q3 experts. [Measurement procedure and selector comparison](../wiki.md#paired-q2-and-causal-drafting)

## Paired decode trials

December 11, 2026 · M5 Pro · native Metal 4 + Core ML projections · original Kitani hybrid Q3e, K=7, cutoff 0.45, consistent verification, 262,144 context capacity. Each arm uses all 36 original tasks at temperature zero. Each task has a fresh prefill, its original seed and a 768-token cap. The clocks measure decode, excluding prompt work, network and grading.

| Worker and arm | Pass | Held out | Output | Wall s | GPU s | Outside GPU s | Wall tok/s | Passing tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Rollback control](reference/chain-control.csv) | 31 | 9 | 8,415 | 45.969 | 43.326 | 2.643 | 183.06 | 145.27 |
| [Queue next draft](reference/chain-trial.csv) | 31 | 9 | 8,415 | 45.830 | 43.341 | 2.489 | 183.61 | 145.71 |
| [Instrumented control](reference/exact-control.csv) | 31 | 9 | 8,415 | 47.371 | 44.491 | 2.880 | 177.64 | 140.97 |
| [Selector + narrow Q3](reference/exact-trial.csv) | 31 | 9 | 8,415 | 46.930 | 44.281 | 2.649 | 179.31 | 142.30 |
| [Reverse control](reference/reverse-control.csv) | 31 | 9 | 8,415 | 46.823 | 43.773 | 3.050 | 179.72 | 142.62 |
| [Reverse selector + Q3](reference/reverse-trial.csv) | 31 | 9 | 8,415 | 46.617 | 43.694 | 2.923 | 180.51 | 143.25 |

The [standalone release at `c18dada`](reference/release-c18dada.csv) scored 31/36 and 9/12 held out. All replies matched. Its 47.152 wall seconds included 43.964 GPU seconds and 3.188 seconds outside measured GPU work. The worker delivered 178.47 wall tok/s and 141.63 passing tok/s. This is a separate session with the regular executable.

Each pair used the same worker process. Requests ran control then candidate for the first task, candidate then control for the next, alternating throughout the suite. The adapter reports the actual arm. Capture rejects an unexpected order, a reused prefill or more than one timing record. The comparisons require all answer digests, lengths, finish reasons and executable verdicts to match. Wall-rate change is control time divided by candidate time minus one. The interval uses 10,000 bootstrap resamples of whole task pairs with replacement and seed 20261211. It describes variation across this suite. It cannot bound differences between hardware sessions.

- [Rollback chain](https://github.com/mhudecheck/qwen4_a3b_mac/commit/0d023e4) improved wall rate by 0.302% across 20 faster tasks. The 95% interval spans −0.335% to +0.907%. All 780 queued drafts were consumed. This experiment charges the draft to the step that queued it. The queue is drained before returning to the caller.
- [Paired selector and Q3 worker](https://github.com/mhudecheck/qwen4_a3b_mac/commit/387f2ee) improved wall rate by 0.940% across 26 faster tasks. The interval spans +0.367% to +1.559%. Both arms ran 1,973 cycles and accepted 6,477 of 8,187 proposals. The control retained the old greedy loop and direct-mapped cache. The candidate used the confidence cut, four-way cache and narrower gate/up path. Each arm had its own cache. The target took 39.724 → 39.526 GPU seconds, and selection took 422.0 → 271.9 ms. This comparison estimates the **combined** effect.

The reverse-order comparison gained 0.442% with 21 faster tasks. Its interval spans −0.389% to +1.243%. Selection took 650.8 → 453.1 ms and the target took 39.070 → 38.987 GPU seconds. Summing both rounds by task ID before resampling yields 178.67 → 179.91 wall tok/s, **+0.692%**, with 29 faster tasks and an interval of +0.326% to +1.111%. GPU and host time both fell. The two changes leave proposal counts and arithmetic unchanged.

The [gate/up measurements](reference/q3-narrow-kernels.csv) compare 84 recorded and 24 synthetic routing cases. The narrow dispatch applies at widths two through five. Six warmups preceded 25 interleaved commands per arm. All cases matched byte for byte. The median paired GPU-time reduction across the 48 eligible recorded cases was 4.47%. Absolute times include the first fixtures during the clock ramp.

### Matrix mixer counterexample

The [matrix mixer](https://github.com/mhudecheck/qwen4_a3b_mac/commit/ee638e1) changes FP32 reduction order. The [microbenchmark](reference/hc-matrix-kernels.csv) times the entire mixer with three warmups and 11 rotated batches of 32 calls per variant over four trials. With injection enabled at width eight, using both matrix projections cut the median from 35.86 to 27.53 µs. Down alone took 30.02 µs and up alone 33.60 µs. Run `make bench-hc-matrix` in the experimental worktree.

The [standalone suite](reference/hc-matrix.csv) with `QWEN4_HC_MATRIX=1` scored 29/36, including 9/12 held out, at 177.31 wall tok/s and 137.29 passing tok/s. It generated 8,291 tokens in 46.76 seconds and changed 31 replies. It fixed `exact_steps` and `exact_tags`, but lost `merge_streams`, `depth_totals`, `previous_revision` and `price_drops`. Different output prevents a paired speed claim. This kernel stays off the release path.

### Repeating the comparison

Build the rollback branch with `make` and set `QWEN4_CHAIN_COMPARE=1` for its worker. For the selector comparison, use the dedicated `perf/paired-decode` branch and `make build/qwen4_host_timing`. Run each adapter from its own checkout for matching shaders. Start with an idle worker and no requests before capture. Use the benchmark driver on main. The reverse round starts a fresh worker, reverses the task order and keeps each task's seed. Replace `pair_trial` with `chain_enabled` for the rollback comparison.

```sh
python3 -B tools/coding_suite/bench.py --server-log "$LOG" --out control.csv \
    --candidate-out trial.csv --paired-stat pair_trial --compare docs/reference/precision-production.csv
python3 -B tools/coding_suite/bench.py --server-log "$NEW_LOG" --out reverse-control.csv \
    --candidate-out reverse-trial.csv --paired-stat pair_trial --reverse-order
python3 -B tools/coding_suite/bench.py --csv docs/reference/exact-control.csv \
    --paired-csv docs/reference/exact-trial.csv \
    --repeat-pair docs/reference/reverse-control.csv docs/reference/reverse-trial.csv
python3 -B tools/coding_suite/host_profile.py docs/reference/exact-{control,trial}.csv
```

### Q2 gate and up projections on the experimental branch

[The specialized interleaved Q2 verifier](https://github.com/mhudecheck/qwen4_a3b_mac/commit/6c32d19) keeps layout, routing and FP32 reduction order. The [five routing patterns](reference/q2-gate-patterns.csv) shift an eight-expert set by 0, 1, 2, 4 or 8 per row. Three warmups and nine shuffled measurements of eight dispatches per configuration covered all widths 2–8. All 35 cases were byte-exact and faster, with a median paired GPU reduction of 22.32%.

Run `QWEN4_Q2_PAIR_BENCH=1 build/qwen4_m5 verify --seed 0` on `perf/sota-integration` for the [independent Metal 4 comparison](reference/q2-gate-down.csv) on the paired down fixture. At M=8 gate/up fell from 179.91 to 139.52 µs. Q2 down took 66.20 µs with input sums, compared with 144.68 µs for the unpaired path and 79.45 µs for paired Q3 down. These are separate kernel timings. Q3 gate/up, FWHT, dense layers, the draft and host costs are outside this comparison. The Q2 target remains unqualified.

## Adaptive Q3 expert pairing

The [adaptive experiment](https://github.com/mhudecheck/qwen4_a3b_mac/commit/2a82110) used the existing input-sum dispatch to choose verifier row pairs with maximum expert overlap. Each row retained its original order of FP32 accumulation. The [60 cases](reference/adaptive-pairs.csv) use routing plans from layers 0, 9 and 21, widths 4–8 and synthetic activations and weights. Timing includes planning, input sums and down projection. Five warmup batches precede thirteen timed batches of six calls per arm in alternating order.

All 60 outputs matched exactly. Total logical expert visits fell from 2,484 to 2,304 (−7.25%). At width eight, average visits fell from 54.42 to 49.92. These counts do not measure physical DRAM traffic. Median GPU time **rose 2.57%**, with only one faster case. The extra routing work outweighed any observed benefit. Production keeps adjacent pairs. The opt-in branch passed 101/101 native checks at seed 0. [GitHub build](https://github.com/mhudecheck/qwen4_a3b_mac/actions/runs/48919493376)

## Direct BF16 conversion of all routed experts

The [uniform packer](../tools/precision/README.md) preserves the production Q3_G64 ABI. The [source and packed tensor hashes](reference/bf16-q3-manifest.csv) identify all 40 pairs of tensors and CPU conversion times. The source is Kitani revision `850b985a8b6cdad6f2637dcffaa2f8d1dd6e8ce9`. The run used the Q3 path in [the integration worktree](https://github.com/mhudecheck/qwen4_a3b_mac/commit/4b09a65) and eight CPU workers. The Q3-only port in [main](https://github.com/mhudecheck/qwen4_a3b_mac/commit/07fd44c) leaves the regular executable byte-identical. The 127.889 s total for the 40 layer conversions includes reading and hashing those inputs. Download waits, unchanged file ranges, final verification and training are additional.

Both checkpoints have 15,719,596,032 bytes. Readback checked all 80 output digests, the identical directory, all other weights and all padding. The new target SHA-256 is `53df01fb4349c5d42a5b240df8de3931fc0c61f7ad960ecbcf67a23f9b936df2`. The collector used 64 training prefixes, 11,513 positions and 92,104 expert assignments per layer. Of the 10,240 expert and layer combinations, 468 were never routed. Their groups used the layer pool.

| [Independent BF16 reconstruction sample](reference/bf16-q3-reconstruction.csv) | Rows | Change in MSE | Change in activation-weighted squared error | Old cosine | New cosine |
|---|---:|---:|---:|---:|---:|
| Gate and up | 81,920 | −20.73% | −33.38% | 0.98057 | 0.98429 |
| Down | 81,920 | −17.94% | −47.36% | 0.98126 | 0.98434 |

The independent decoder sampled four pairs of rows per expert per tensor, across every layer. The change in weighted error is the ratio of summed losses minus one. It improved in all 80 sampled tensors. The weights on the errors come from the same activation statistics as the fit. The coding suite is a separate evaluation.

### Target-specific draft and coding evaluation

The new target supplied all teacher states for 64 training and 16 validation prompts. The run used one epoch at teacher temperature 1.0. All 10,990 causal teacher winners matched replay, including 8,680 training rows. The fitted projection and codebooks and the folded last-layer bias update fit in the original draft. The screen was rebound to the new draft hash. [Capture, fit and live worker receipts](reference/bf16-q3-refit.json) record SHA-256 identities. No task from the coding suite was used for fitting.

| Same 699 validation windows | Conditional KL | Accepted | Proposals | Mean emitted per window |
|---|---:|---:|---:|---:|
| Original draft, offline teacher replay | 0.907790 | 1,693 | 2,430 | 3.4220 |
| Refitted draft, epoch 1 | 0.812844 | 1,661 | 2,362 | 3.3763 |

Only the refitted pair entered the live coding test on this changed target. The regular engine loaded 17,823,072,256 Metal bytes in each configuration. The two weights and the two drafts changed together. The comparison can establish the net outcome, but cannot attribute an individual changed answer to either component.

| 36 fresh tasks | Pass | Held out | Tokens | Wall s | GPU s | Wall tok/s | Passing tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Original Q3, before packing](reference/release-c18dada.csv) | 31 | 9 | 8,415 | 47.15 | 43.96 | 178.47 | 141.63 |
| [All BF16-derived experts and refitted draft](reference/bf16-q3-refit.csv) | 28 | 7 | 6,836 | 37.96 | 35.38 | 180.08 | 140.70 |
| [Original Q3, restored](reference/bf16-q3-control.csv) | 31 | 9 | 8,415 | 53.29 | 50.08 | 157.91 | 125.31 |
| [Original Q3, repeat](reference/bf16-q3-repeat.csv) | 31 | 9 | 8,415 | 51.26 | 48.14 | 164.16 | 130.27 |

All three original-weight runs had identical answers, lengths, stop reasons and verdicts. GPU execution varied by 6.12 seconds. Time outside measured GPU work was 3.19, 3.21 and 3.12 seconds. No thermal or performance warning was recorded by `pmset -g therm` between the two restored runs. This cannot rule out different power or clock states. No GPU frequency or memory-controller counter was recorded. These separate sessions do not establish a speedup for the changed model.

The candidate changed every answer. It gained `exact_steps` and `first_or_change`. It lost `merge_streams`, `independent_sum`, `depth_totals`, `price_drops` and `ancestor_depth`. The two held-out losses were `depth_totals` and `ancestor_depth`. No response reached the length limit. The lower task score excludes this candidate from production even though the file size and kernel selection stayed the same.

## Parallel verifier QSA normalization and rotary embedding

For Q4 KV at widths 2–8 the verifier replaces a 19-group loop over rows with one group per token and Q or KV head, two groups per token for the index queries and one group for the compression ring. The ring group snapshots four old slots, stages up to eight additions in chronological order and computes up to two completed groups. Its backup keeps the prior rollback layout. Each head uses the same RMS reduction tree, RoPE math and Q4 codec. The projection and attention stay separate.

The [M5 Pro measurements](reference/qsa-parallel.csv) use synthetic projections and norm vectors. All 96 cases matched byte for byte on Q, gate, Q4 keys, Q4 values, index queries, ring, compressed keys and rollback buffer, including untouched slots and guards. Cases cover widths 1–8, every starting ring slot and positions 0–3, 2048–2051 and 4100–4103. The standalone harness pads the new grid by one group for parity only. Width 1 remains on its existing production path.

| Verifier rows | Batch µs | Parallel µs | Paired latency reduction |
|---:|---:|---:|---:|
| 2 | 5.28 | 3.32 | 36.96% |
| 3 | 6.67 | 3.71 | 44.29% |
| 4 | 7.80 | 3.93 | 49.69% |
| 5 | 8.91 | 4.52 | 49.27% |
| 6 | 10.28 | 4.96 | 51.75% |
| 7 | 11.61 | 5.42 | 53.34% |
| 8 | 12.73 | 5.83 | 54.24% |

The parallel path won all 28 paired measurements at widths 2–8, with a median latency reduction of 49.74%. At width 8 the 6.90 µs difference per layer would save about 69 µs across ten QSA layers if it carries over unchanged.

Timings use GPU command duration divided by 96 barrier-separated dispatches over the same buffers. Four warmups precede 13 alternating measurements per arm. The table takes the median of per-position medians at positions 2048–2051. The percentage column takes the median of the paired reductions. Results exclude projection, attention, rollback execution, host work and model loading. They measure latency for one kernel on warm buffers. Physical DRAM traffic and end-to-end token throughput require independent measurements.

Run from the repository root with an idle GPU.

```sh
mkdir -p build
clang++ -isysroot "$(make -s print-sdkroot)" -mmacosx-version-min=26.0 -std=c++20 -fobjc-arc -O3 \
    -Iinclude -Wall -Wextra -Werror -framework Metal -framework Foundation \
    tests/qsa_parallel.mm -o build/qsa-parallel
./build/qsa-parallel > build/qsa-parallel.csv
```

### Screening the greedy target vocabulary

The [paired research build](https://github.com/mhudecheck/qwen4_a3b_mac/tree/perf/target-screen-pair) uses the same Kitani Q3 target, Q4 head, draft, cutoff, prompt policy and Metal 4 execution as the production control. It runs both arms in a single worker, alternating the order for each new task. Each request starts with fresh prefill. A request marker selects the experimental arm in that build only. The release exposes a process-wide opt-in `--approx-target-screen` alongside `--profile fast`. Default greedy verification and penalized sampling retain the full head.

The target screen reuses the draft's fitted rank-256 basis and shuffled Q4 catalog. Each of two equal vocabulary slices uses 1,024 buckets. Four scores per bucket survive for each target row. The new scorer evaluates these global token IDs in pairs using the packed head's FP32 accumulation order and original Q4_G64 weights. The winner uses the lower ID on ties. The parity test presents all tokens in different orders for widths two through eight. It checks bitwise winning scores, per-row NaN isolation and an out-of-range candidate. **Retrieval is approximate.** Rescoring every retained token cannot recover a winner omitted by the screen. In particular, the test cannot promise unchanged multilingual or long-context responses.

An initial NumPy estimate of the draft screen used the 2,539 valid teacher positions on the independent validation prompts in the DFlash2 fitting corpus. It counted 12 missing winners at 128 buckets of four. Rounding partition boundaries up to whole slots estimated zero misses at 1,024 buckets. This was an exploratory ranking estimate. The actual native test used 2,048 buckets, the Metal screen and original coding prompts. No training used those 36 tasks.

The score buffer is already sized for seven full draft rows. Processing the catalog in halves fits eight verifier rows. The final hidden states, query projections and candidate IDs use existing verifier scratch after attention. The screen payload is 38,793,216 bytes. Original Q4 rows cost 1,152 bytes each, so at width eight the screen plus all requested candidate weights total 114,290,688 bytes versus 286,064,640 bytes for one complete head. This excludes intermediate traffic, repeated accesses and cache behavior.

| Alternating requests | Checks | Held out | Decode s | GPU s | Wall tok/s | Passing tok/s |
|---|---:|---:|---:|---:|---:|---:|
| [All vocabulary rows](reference/target-head-full.csv) | 31/36 | 9/12 | 47.73 | 44.38 | 176.31 | 139.92 |
| [8,192 per row](reference/target-head-screened.csv) | 31/36 | 9/12 | 45.21 | 42.02 | 186.12 | 147.71 |

All 36 reply texts, lengths, finish reasons and verdicts matched, including the original five failures. The two arms spent 3.35 and 3.19 seconds outside reported GPU work. The within-pair change was +5.567%, with a 95% interval of +4.513% to +6.606% by resampling 36 task pairs. The retrieved screen won 35 pairs. The two runs used the same original target checkpoint, so the existing draft and fitted screen stayed in place.

```sh
python3 -B tools/coding_suite/bench.py --csv docs/reference/target-head-full.csv \
  --compare docs/reference/release-c18dada.csv --paired-csv docs/reference/target-head-screened.csv
```

For a fresh comparison on the research branch, run the [original fast profile](../tools/coding_suite/README.md#measure-the-running-profile) once and pass `--paired-stat pair_trial --candidate-out build/screened.csv` with the usual log and control output to that branch's benchmark. The normal adapter does not accept that per-request switch.
