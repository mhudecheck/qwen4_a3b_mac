# Experimental projection arithmetic

Only this branch accepts `--projection-trial fast-math` or `--projection-trial qsa-matrix`. Leave the option out for the standard arithmetic. Both experiments changed answers and failed the 31/36 coding gate on the M5 Pro. They are for reproducing the measured regressions.

The fast-math option compiles variants for the two batched DeltaNet input projections and seven DFlash2 operations. The Q4 draft projections require MPP support. All other entry points use their normal libraries. The matrix option covers six to eight QSA verifier rows. It leaves the affine calculation and matrix operands in FP32 but changes the order of the dot products. This overrides the usual common projection order across verifier widths even with `--consistent-verify`.

Run the branch checks in this checkout so the binary sees the matching shaders.

```sh
make -j4
./build/qwen4_m5 verify --seed 1 --projection-trial fast-math
./build/qwen4_m5 verify --seed 1 --projection-trial qsa-matrix
```

The native suite compares the matrix projection to all four raw channel arrays at widths two through eight. It checks the relative L2 error of each array, launches a padded grid and protects unused token columns with sentinels. It also keeps the exact FP32 comparison of the deployed packed projection. The suite checks numerical tolerances. It cannot establish that greedy answers will remain identical.

For a complete run, follow the [native coding benchmark](../tools/coding_suite/README.md#measure-the-running-profile) and add one trial flag to the adapter command. Keep only one full worker loaded. Use a different CSV filename per run and omit `--compare` during capture. The command exits with a mismatch when different answers are compared. The original measurements alternated control and trial within one diagnostic worker, so timing from separate server runs may differ.
