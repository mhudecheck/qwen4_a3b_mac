#!/usr/bin/env bash
# Separate release gate: this prompt is known to diverge on the original engine.
set -euo pipefail
out=${1:?usage: bash tools/check_decode_parity.sh NEW_OUTPUT_DIRECTORY}
mkdir "$out"
weights=${WEIGHTS:-models/qwen4_a3b_hybrid_q3e.q4m5}
engram=${ENGRAM:-models/qwen4_a3b_4bit_v2.engram}
draft=${DFLASH2:-models/qwen4_a3b_dflash2_q4.q4m5}
for mode in none dflash2; do
  for run in 1 2; do
    extra=(); if [[ $mode == dflash2 ]]; then extra=(--dflash2 "$draft" --draft-k 3 --shortlist 32768); fi
    ./build/qwen4_m5 run --weights "$weights" --engram "$engram" --spec "$mode" \
      --tokens 248045,846 --steps 24 --ignore-eos --kv-cache q4 --max-context 512 --prefill-chunk 32 \
      ${extra[@]+"${extra[@]}"} > "$out/$mode-$run.ids" 2> "$out/$mode-$run.log"
  done
done
python3 - "$out" <<'PY'
from pathlib import Path
import re, sys
out = Path(sys.argv[1]); baseline = (out / 'none-1.ids').read_text().strip().split(',')
errors = []
for path in sorted(out.glob('*.ids')):
    tokens = path.read_text().strip().split(',')
    if len(tokens) != 24 or not all(t.isdigit() for t in tokens):
        errors.append(f'{path.name}: expected 24 token IDs'); continue
    for i, (expected, actual) in enumerate(zip(baseline, tokens)):
        if expected != actual:
            errors.append(f'{path.name}: token {i + 1}: expected {expected}, got {actual}'); break
stats = [re.search(r'drafts=(\d+) accepted=(\d+)', p.read_text()) for p in out.glob('dflash2-*.log')]
if not any(m and 0 < int(m[2]) < int(m[1]) for m in stats):
    errors.append('partial acceptance not exercised: inspect draft statistics')
if errors: sys.exit('\n'.join(errors))
print('PASS: repeat and cross-mode token parity; both acceptance and rejection exercised')
PY
