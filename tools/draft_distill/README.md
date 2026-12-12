# Offline DFlash2 selector and final MLP fit

This experiment uses the production Kitani hybrid Q3e target, fitted seven-token DFlash2 draft, projected screen and 0.45 confidence cutoff. The [results](../../docs/BENCHMARKS.md#joint-dflash2-selector-and-final-layer-fit) support keeping the original Pi draft. The experimental weights are local.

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

## Causal selector prototype

The five target taps correspond to the outputs of layers 19, 23, 27, 31 and 35. The four residual streams collapse into the mixed attention inputs at **zero-based layers 20, 24, 28, 32 and 36**. See [tap definitions](../../src/engine_pipelines.hpp) and [verification](../../src/spec_verify.mm). These tensors condition the parallel draft. The [deployed greedy selector](../../src/dflash2.mm) conditions each candidate score on the immediately preceding choice via a predecessor codebook, the projected draft query and a successor codebook. With the draft features held fixed, histories ending in the same token produce identical next scores.

[The experiment](microhead.py) adds one 32-unit recurrent layer with 25,600 FP32 parameters. It resets its state to zero for each speculative block. With predecessor embedding `p`, projected query `q` and successor embedding `s`, the recurrence is

```text
h[t] = tanh((8 p) Wtoken + (q / 16) Wquery + h[t-1] Wrecur)
score = unary + dot(s, p * q + h[t] Woutput)
```

Each chosen token becomes the next predecessor. Earlier choices can now influence later scores even when two paths converge on the same token. The fixed shortlist still limits every prediction to the original 16 candidates. The [native implementation](microhead.hpp) and [CPU replay](replay_microhead.cpp) use the same successor dot routine as the engine and a portable file format for little-endian Apple silicon. A 102,480-byte file contains the dimensions, starting draft SHA-256, payload SHA-256 and four row-major FP32 matrices. The prototype stays outside production inference.

Using the synthetic tapes and shell variables above, these commands reproduce the calibrated fit and native parity check. Use a Python interpreter with NumPy.

```sh
clang++ -std=c++20 -O3 -ffp-contract=off -mmacosx-version-min=26.0 \
  -isysroot "$(make -s print-sdkroot)" -Iinclude -Isrc \
  tools/draft_distill/replay_microhead.cpp -o build/replay_microhead
python3 -B -m unittest discover -s tools/draft_distill -p test_microhead.py
VECLIB_MAXIMUM_THREADS=1 python3 -B tools/draft_distill/microhead.py build/draft-tapes \
  --draft "$draft" --target "$target" --output build/microhead \
  --calibrate --native build/replay_microhead
```

Training used 8,514 causal rows across 2,869 windows from 64 fitting prompts. The teacher supplies a distribution over the 16 candidates at each position reached by the live verifier. We skipped rows where the correct token was unavailable. Training used teacher forcing and backpropagation through the entire window. Replay uses only the known anchor, the draft features, and its own choices. The 0.45 confidence cut and accepted prefix length matched every recorded baseline window. No coding suite examples entered this fit.

Calibration held out every fourth fitting prompt within each domain, giving 558 tuning windows. We tried learning rates 0.00025, 0.0005, 0.001 and 0.002 for one through four epochs. The score was accepted tokens minus 0.35 times proposed tokens, a proxy for verification cost. The best setting was 0.002 for two epochs, refitted on all 64 training prompts.

| Replay on 16 separate validation prompts, 705 windows | Accepted | Proposed | Mean emitted per window |
|---|---:|---:|---:|
| Deployed selector | 1,954 | 2,629 | 3.7716 |
| Initial 0.001 fit, one epoch | 1,954 | 2,658 | 3.7716 |
| Calibrated recurrent selector | 1,945 | 2,648 | 3.7589 |
| Calibrated weights with recurrent matrix zeroed | 1,949 | 2,640 | 3.7645 |

The calibrated version improved 27 prefixes, shortened 34 and changed 122 cut lengths. Removing recurrence changed 12 accepted prefix lengths. Native and NumPy greedy replay agreed on all 4,932 choices and 705 widths for both the baseline and calibrated selector. Across nine CPU passes with compact codebooks and caching disabled, median per-window time increased from 3.49 to 9.82 microseconds on the M5 Pro. These timings exclude model execution. The recurrent selector increased verification work and lost nine accepted tokens, so the deployed selector remains in use.
