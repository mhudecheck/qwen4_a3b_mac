"""Collect one layer's diagonal activation moments from training-only QDF1 records."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/draft_distill"))
from records import cycles


def training_ids(tapes):
    manifest = json.loads((tapes / "manifest.json").read_text())
    for i, record in enumerate(manifest):
        if record["split"] != "train":
            continue
        ids = list(map(int, (tapes / f"{i}.ids").read_text().split()))
        for pos, anchor, decisions, *_ in cycles(tapes / f"{i}.bin"):
            if pos > len(ids):
                break  # A skipped draft window contains no verified IDs.
            for j, token in enumerate((anchor, *decisions), pos):
                if j == len(ids):
                    ids.append(int(token))
                elif ids[j] != token:
                    raise ValueError("inconsistent causal prefix")
            if len(ids) >= 256:
                break
        if len(ids) < 24:
            raise ValueError("insufficient prefix for grouped activation capture")
        yield ids[:256]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "engram", "tapes", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--layer", type=int, required=True, choices=range(40))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    dest = args.output / f"{args.layer}.npz"
    if dest.exists():
        raise FileExistsError(dest)
    examples = list(training_ids(args.tapes))
    print(len(examples), "train prefixes,", sum(map(len, examples)), "tokens", flush=True)
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        prompts = Path(temp) / "prompts.ids"
        prompts.write_text("".join(" ".join(map(str, seq)) + "\n" for seq in examples))
        data = subprocess.check_output([ROOT / "build/collect_hessian", args.base.resolve(),
                                        args.engram.resolve(), str(args.layer), prompts.resolve()], cwd=ROOT)
        gate, down, counts = np.split(np.frombuffer(data, dtype="<f8"), [256*2048, 256*(2048+512)])
        counts = counts.view("<u8")
        if counts.size != 256 or counts.sum() != 8*sum(map(len, examples)):
            raise ValueError("incomplete grouped capture")
        print("Routed counts (min, median, max)", counts.min(), np.median(counts), counts.max())
        partial = Path(temp) / "diag.npz"
        np.savez(partial, gate=gate.reshape(256, 2048), down=down.reshape(256, 512), counts=counts)
        os.link(partial, dest)


if __name__ == "__main__":
    main()
