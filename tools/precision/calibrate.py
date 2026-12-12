"""Collect one or all layers' activation moments in one pass over training-only QDF1 prefixes."""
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


LAYERS, EXPERTS, HIDDEN, INTERMEDIATE = 40, 256, 2048, 512


def read_layer(stream, positions, layer):
    values = EXPERTS * (HIDDEN + INTERMEDIATE)
    size = 8 * (values + EXPERTS)
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"truncated capture at layer {layer}")
    moments = np.frombuffer(data, dtype="<f8", count=values)
    counts = np.frombuffer(data, dtype="<u8", offset=8 * values)
    if np.any(counts > positions) or counts.sum() != 8 * positions:
        raise ValueError(f"incomplete grouped capture at layer {layer}")
    if not np.isfinite(moments).all() or moments.min() < 0:
        raise ValueError(f"invalid activation moments at layer {layer}")
    offset = EXPERTS * HIDDEN
    return moments[:offset].reshape(EXPERTS, HIDDEN), moments[offset:].reshape(EXPERTS, INTERMEDIATE), counts


def capture(base, engram, tapes, output, layer):
    layers = range(LAYERS) if layer is None else [layer]
    output.mkdir(exist_ok=True, parents=True)
    paths = [output / f"{index}.npz" for index in layers]
    for dest in paths:
        if os.path.lexists(dest):
            raise FileExistsError(dest)
    examples = list(training_ids(tapes))
    positions = sum(map(len, examples))
    if not positions:
        raise ValueError("no training prefixes")
    print(len(examples), "train prefixes,", positions, "tokens", flush=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        temp = Path(tmp)
        prompts = temp / "prompts.ids"
        prompts.write_text("".join(" ".join(map(str, seq)) + "\n" for seq in examples))
        command = [ROOT / "build/collect_hessian", base.resolve(), engram.resolve(),
                   "all" if layer is None else str(layer), prompts.resolve()]
        # Drain one layer at a time. Keep the 200 MiB native accumulator out
        # of Python's heap and publish nothing until the entire run succeeds.
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE) as proc:
            for index, dest in zip(layers, paths):
                gate, down, counts = read_layer(proc.stdout, positions, index)
                print(index, "routed counts (min, median, max)", counts.min(), np.median(counts), counts.max())
                np.savez(temp / dest.name, gate=gate, down=down, counts=counts)
            if proc.stdout.read(1):
                raise ValueError("unexpected trailing calibration data")
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, command)

        published = []
        try:
            for dest in paths:
                os.link(temp / dest.name, dest)
                published.append(dest)
        except OSError:
            for dest in published:
                if dest.exists() and dest.samefile(temp / dest.name):
                    dest.unlink()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "engram", "tapes", "output"):
        parser.add_argument(arg, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--layer", type=int, choices=range(LAYERS))
    mode.add_argument("--all-layers", action="store_true", help="write 0.npz through 39.npz")
    args = parser.parse_args()
    capture(args.base, args.engram, args.tapes, args.output, args.layer)


if __name__ == "__main__":
    main()
