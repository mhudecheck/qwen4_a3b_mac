# Native Pi coding benchmark

This is the 36-task workload behind the [published release tables](../../docs/reference/strict-fe673c3.csv). The three languages contribute 12 tasks each. Within each language, eight prompts belong to the training split and four to held-out task families. The split was defined before fitting the draft. Repeated evaluation of these same held-out families limits how well the scores predict results on unseen code.

## Audit a published run

From the repository root, run the following with Python 3.11 or newer. This mode needs no model or server.

```sh
python3 -B tools/coding_suite/bench.py --csv docs/reference/strict-fe673c3.csv \
  --compare docs/reference/draft-aafb392.csv
python3 -B tools/coding_suite/replay.py
python3 -B tools/coding_suite/validate.py --manifest
```

The audit recomputes pooled rates from the per-task times and reports each language and split separately. It checks for missing or duplicate tasks, invalid timings, and unexpected language or split labels. The optional comparison checks SHA-256 of the UTF-8 reply, decoded length, finish reason and verdict for every task. A hash comparison requires an independently collected run to test the model. Reading a table alone cannot rerun the executable checks.

The [replay audit](replay.py) verifies that every task has both rounds, matches reply digests to the control and checks the draft timings against the release table. It recomputes the first-use and warm costs, pooled throughput and 95% paired intervals for [both command replay experiments](../../docs/BENCHMARKS.md#replaying-metal-commands-during-speculative-decoding).

## Check the fixtures on macOS

```sh
make test-coding-suite
```

The self-test runs the reference answers and negative controls. Python and JavaScript run in separate processes with a CPU limit, a wall timeout and a deny-default macOS sandbox. The JavaScript helper links Apple's JavaScriptCore. The current SDK warns that the sandbox API is deprecated. Sandbox startup failure stops validation. Use this tester only with the controlled local benchmark workload.

Python and JavaScript have 114 fixed and 288 seeded function cases, including checks for input changes. SQLite runs 74 queries including empty tables and shuffled insertions. It uses an in-memory database, read-only statements, a function allowlist and an instruction budget. The checks cover the fixture data. They cannot prove general correctness or time complexity.

Only responses ending with `stop` can pass. The historical checker accepts one recognized fenced block or plain source without fences, and rejects multiple blocks. It ignores prose outside a single block. To check an existing local run, pass `--answers PATH` to `validate.py` with one JSON object per line containing `id`, `answer` and `finish` for every task. The live runner keeps only hashes and measurements in its CSV.

## Measure the running profile

Use a single idle local listener. On this 24 GiB machine a second full model can disrupt Metal prefill. The commands below show the measured profile if starting from a stopped service. They require the local [Kitani pack and Neural Engine packages](../../README.md#kitani-qwen4-35b-a3b-uncensored), fitted DFlash2 checkpoint, vocabulary screen and token prior. Model files and trained artifacts are excluded from Git. The [fitting notes](../../docs/BENCHMARKS.md#dynamic-draft-vocabulary-with-a-projected-head) describe the projected vocabulary.

```sh
make -j4
python3 -u tools/serve_openai.py \
  --weights models/qwen4_a3b_kitani_uncensored_hybrid_q3e.q4m5 \
  --max-context 262144 --parallel-verify --matrix-delta-verify --consistent-verify \
  --draft-k 7 --min-draft-confidence 0.45 --prompt-lookup-width 128 \
  --dflash2 models/qwen4_a3b_dflash2_q4_coding_affine.q4m5 \
  --draft-screen models/qwen4_a3b_kitani_draft_screen_coding_affine.q4ds \
  --draft-shortlist-prior models/qwen4_a3b_coding_syntax_2048.ids \
  --ane-ple models/qwen4_a3b_kitani_ple.mlpackage --ane-min-rows 128 \
  --ane-draft-context models/qwen4_a3b_dflash2_context.mlpackage \
  --temp 0 --repeat-penalty 1 --presence-penalty 0 2>>build/pi-bench.log
```

In a second terminal, point the runner at the listener's stderr log and choose a new output filename. Each request sends a single user prompt with temperature zero, reasoning disabled, a 768-token cap and a per-task seed. Only the prompt field goes to the model. The native worker supplies token counts and times. The runner rejects ambiguous log records, multiple decode passes and token-count mismatches.

```sh
python3 -B tools/coding_suite/bench.py --server-log build/pi-bench.log \
  --out build/coding-release.csv --compare docs/reference/strict-fe673c3.csv
```

An interrupted run leaves a partial CSV. The auditor rejects it. Use another filename to start a fresh run. The runner does not launch, replace or stop Pi. A live run measures the selected release. The historical same-process comparison used a separate instrumented binary with both kernels and a second round in reversed order. The published CSV preserves the times for both rounds.

## Reading the rates

* Wall decode divides all decoded tokens by summed native decode seconds. It includes draft, target and rollback work. Load, prompt prefill, client queueing and validation are excluded.
* The first answer token comes from prefill. When a reply stops at EOS, native decode includes EOS and HTTP usage excludes it, so the two counts agree. A reply that exhausts the 768-token cap has 767 timed decode tokens. The checker counts it as a failure and includes its entire decode time.
* Passing throughput uses the same elapsed time, counting only the tokens from passing answers. Long successful replies count more than short ones. Also compare the pass count and length.
* GPU decode uses the sum of each task's token count divided by its reported GPU rate. Per-task rates are rounded in the native log, so the reconstructed time is approximate.
* New captures retain fresh input counts, prefill rates, tokens per cycle, draft acceptance in percent, Neural Engine row counts and loop guard status. The runner rejects parked or partially reused prompts when the worker reports these fields. Earlier tables remain readable.
* Pooled comparisons keep both rounds of each task together. Each task contributes twice to the displayed pass and token counts. Separate release measurements cover each task once.
