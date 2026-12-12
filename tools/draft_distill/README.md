# Offline DFlash2 selector and final MLP fit

This experiment uses the production Kitani hybrid Q3e target, fitted seven-token DFlash2 draft, projected screen and 0.45 confidence cutoff. The [results](../../docs/BENCHMARKS.md#joint-dflash2-selector-and-final-layer-fit) support keeping the original Pi draft. The experimental weights are local.

## Refit before benchmarking a changed target

A new expert pack can keep the same language head. The native screen checks its head and draft hashes, so those checks alone cannot establish which target supplied the teacher states. Use [refit.py](refit.py) for every changed target. The historical unbound procedure below reproduces the original experiment only.

Use Python 3.11 or later with NumPy. Set `target` to the **new** full Q4M5 file, and `draft` and `screen` to the compatible starting pair. Choose fresh local directories. Prepare the prompt IDs first.

```sh
make -j4 build/qwen4_draft_collect
tapes="$PWD/build/new-target-tapes"
fit="$PWD/build/new-target-fit"
python3 -B tools/draft_distill/collect.py prepare "$tapes"
```

At an idle boundary, run the [coding profile](../coding_suite/README.md#measure-the-running-profile) with `QWEN4_DRAFT_CORPUS="$tapes"`, `--engine build/qwen4_draft_collect`, `--weights "$target"`, `--dflash2 "$draft"` and `--draft-screen "$screen"`. Keep one worker. The first command below records the complete 80-prompt corpus through the local listener on port 8080. It uses the existing collector and refuses to adopt old recordings.

```sh
python3 -B tools/draft_distill/refit.py collect "$tapes" \
  --target "$target" --draft "$draft" --screen "$screen"
python3 -B tools/draft_distill/refit.py fit "$tapes" \
  --target "$target" --draft "$draft" --screen "$screen" --output "$fit" --epochs 1
```

Collection checks the worker before and after recording. It resolves worker paths relative to its working directory and checks the mapped target and draft inodes with macOS `lsof`. The screen is read at startup, so the live check uses its command-line path. Keep the files unchanged while the worker runs. Collection writes `capture.json` with SHA-256 hashes of the complete target, starting draft and screen, and a combined digest of the manifest, prompt IDs and binary tapes. Large files are hashed in 2 MiB chunks.

The fit command checks those inputs, runs the existing trainer and packs its final epoch. It writes `refit.json` only after the inputs still match and the resulting draft and screen both differ from their originals. Keep the tapes, receipts and selected epoch file until verification. The receipts detect accidental substitution within a trusted local workspace.

At an idle boundary, start the regular native worker with the same target, `--dflash2 "$fit/draft.q4m5"` and `--draft-screen "$fit/screen.q4ds"`. Record a new log at `$log` and choose a fresh CSV path in `$csv`. Gate the benchmark on a successful live verification.

```sh
python3 -B tools/draft_distill/refit.py verify "$tapes" --output "$fit" \
  --target "$target" --draft "$fit/draft.q4m5" --screen "$fit/screen.q4ds" --live && \
python3 -B tools/coding_suite/bench.py --server-log "$log" --out "$csv"
```

Omit `--live` only for an offline integrity check. The verifier checks the exact full target, tape set, capture receipt, offsets, fitted draft and screen. It makes no inference requests. A passed check establishes which files were used. The coding suite measures their quality and speed.

## Capture a new corpus

The [corpus](prompts.tsv) has 64 fitting prompts and 16 independent validation prompts, with equal counts in Python, JavaScript, SQLite and general writing. No prompt comes from the 36-task speed test. The loader rejects repeated eight-word spans in the questions across examples and against the coding suite. This check catches copied text. Topic independence still needs human review when replacing prompts.

Use a new private working directory. These commands assume the tokenizer and model files used by the [coding profile](../coding_suite/README.md#measure-the-running-profile) are available. The regular engine has no recording code. The separate collector records only requests matching the complete prepared token sequence, the seed and the 288-token limit. A duplicate cannot overwrite an existing recording. Keep the directory local. It contains native activations and token IDs.

```sh
make -j4 build/qwen4_draft_collect
python3 -B tools/draft_distill/collect.py prepare build/draft-tapes
```

Starting from an idle stopped service, use the same launch command as the coding profile with the following two changes. Set `QWEN4_DRAFT_CORPUS="$PWD/build/draft-tapes"` in the environment of the adapter and append `--engine build/qwen4_draft_collect` to its arguments. Use one worker on the 24 GiB machine. Run the following command from another terminal.

```sh
python3 -B tools/draft_distill/collect.py collect build/draft-tapes
```

The client uses the loopback interface on port 8080 and prints each response length, finish reason and SHA-256 digest. Switch back to the regular engine at an idle request boundary when done. The client accepts a half-open range via `--start` and `--end`. Recreate a partial recording in a fresh directory.

## Fit and merge

Use Python 3.11 or later with NumPy. NumPy operates offline on the captured states. Model generation runs on the repository's native engine. Specify fresh output paths.

```sh
draft=models/qwen4_a3b_dflash2_q4_coding_affine.q4m5
screen=models/qwen4_a3b_kitani_draft_screen_coding_affine.q4ds
target=models/qwen4_a3b_kitani_uncensored_hybrid_q3e.q4m5
python3 -B tools/draft_distill/fit.py build/draft-tapes \
  --draft "$draft" --target "$target" --output build/fit
python3 -B tools/pack_draft_biases.py --draft "$draft" --screen "$screen" \
  --offsets build/fit/epoch-1.npz --output-draft build/fit/draft.q4m5 \
  --output-screen build/fit/screen.q4ds
```

The teacher distribution uses the 16 native candidates and adds the native top token once if missing. Only positions up to and including a correction or the available bonus contribute to training. The student follows the true predecessor during fitting. During replay it must choose from the original 16 candidates, conditioned on its own preceding guesses. Baseline acceptance and confidence cuts must reproduce every recorded cycle. Unevaluated tokens beyond the known trajectory earn no credit. Replay cannot account for new shortlists, new contexts or timing.

The trainer uses NumPy Adam updates on the 256 × 2,048 projection and active rows of both codebooks. A rank-eight update to the fifth MLP down projection ties every 64 input columns. It folds into the existing half-precision group biases. Validation includes rounding and leaves the teacher distribution at unit temperature. Use `--teacher-temperature 0.7` with another output directory to reproduce the second fit. The fork counters estimate how often a second choice would match at the first confidence cut. They do not perform verification.

The packer verifies bindings to both the starting draft and the target language head. It checks finite values, sparse row ordering, dimensions, bounds and the projected vocabulary checksum. The projection package gets the new draft digest and keeps the vocabulary payload. Neither training nor inference needs a separate adapter at runtime after the merge.

For native testing, launch the standard engine with the two output paths replacing the original draft and screen. Run the [36-task check](../coding_suite/README.md#measure-the-running-profile), compare every reply, and restore the normal profile at the next idle boundary.

## Measured file digests

| Artifact | SHA-256 |
|---|---|
| Corpus | `70442e3e97959f91b68fce6a1783d425d6ff90d13bc3fa84b78edda73f968efc` |
| Target language head | `0ddddc2b0b862b35d4076c6d5a6b660570c127c26733d1a88c5b6d2fcb55c4d7` |
| Starting draft | `2e4717c0528164881dbe6432de3fec584d28d4250f191893602f26fca765e2b2` |
| Starting screen | `0eb89f67e9e70efe8b42807db009b00882f2d035055fe4a0686026d7514dae69` |
| First epoch at unit temperature | `8983b08da0d60eb9fc3918a85ddee07e524ee4323c1e7209c7204b9b0454151a` |
| Rebound screen | `66b8b8245a70f60aaf6af7ef3f856a1e0f170f300f0e1df69c381cf93d206c9c` |
