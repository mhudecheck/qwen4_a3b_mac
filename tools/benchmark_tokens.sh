#!/usr/bin/env bash
# Run from the repository root, after packing the checkpoints in README.md.
set -euo pipefail
out=${1:?usage: bash tools/benchmark_tokens.sh NEW_OUTPUT_DIRECTORY}
[[ $out == /* ]] || out=./$out
mkdir "$out"  # Do not overwrite another run's evidence.
weights=${WEIGHTS:-models/qwen4_a3b_hybrid_q3e.q4m5}
engram=${ENGRAM:-models/qwen4_a3b_4bit_v2.engram}
draft=${DFLASH2:-models/qwen4_a3b_dflash2_q4.q4m5}
prompt=$(python3 -c 'print(",".join(["846"] * 256))')
common=(--weights "$weights" --engram "$engram" --tokens "$prompt" --steps 24 --ignore-eos --kv-cache q4 --max-context 512 --prefill-chunk 32)
{ git rev-parse HEAD; git status --short; sw_vers; sysctl -n machdep.cpu.brand_string; clang++ --version; xcrun --sdk "${SDKROOT:-/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk}" --show-sdk-version; } > "$out/environment.txt"
printf '%s\n' "$prompt" > "$out/prompt.ids"
for mode in none dflash2; do
  extra=(); if [[ $mode == dflash2 ]]; then extra=(--dflash2 "$draft" --draft-k 3 --shortlist 32768); fi
  for run in warmup 1 2 3; do
    cmd=(./build/qwen4_m5 run "${common[@]}" --spec "$mode" ${extra[@]+"${extra[@]}"})
    {
      printf '%q' "${cmd[0]}"
      printf ' %q' "${cmd[@]:1}"
      printf '\n'
    } > "$out/$mode-$run.command"
    "${cmd[@]}" > "$out/$mode-$run.ids" 2> "$out/$mode-$run.log"
  done
done
# Stable prefixes exercise the saved prompt branch; the second request is not
# an extension of the first response's decoded token history.
printf '4 %s\n4 %s,847\nQUIT\n' "$prompt" "$prompt" | ./build/qwen4_m5 serve --weights "$weights" --engram "$engram" --spec none --kv-cache q4 --max-context 512 --prefill-chunk 32 > "$out/serve.out" 2> "$out/serve.log"
grep -q '^STATS prefill_new=1 ' "$out/serve.out"
# Replay the extended prompt cold to validate restored sequence state, not just cache-hit accounting.
./build/qwen4_m5 run --weights "$weights" --engram "$engram" --tokens "$prompt,847" --steps 4 --ignore-eos \
  --kv-cache q4 --max-context 512 --prefill-chunk 32 --spec none > "$out/serve-cold.ids" 2> "$out/serve-cold.log"
awk '/^TOKENS / {row=$2; n++} END {if (n!=2) exit 1; print row}' "$out/serve.out" > "$out/serve-restored.ids"
cmp "$out/serve-cold.ids" "$out/serve-restored.ids"
awk -F, 'NF == 24 && /^[0-9]+(,[0-9]+)*$/ {valid=1} END {exit !(NR == 1 && valid)}' "$out/none-1.ids"
for mode in none dflash2; do
  for run in 1 2 3; do cmp "$out/none-1.ids" "$out/$mode-$run.ids"; done
done
