#!/usr/bin/env python3
"""Carry the deployed Kitani projections into a freshly packed MLX expert layout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from pack_qwen4 import HEADER, ENTRY, read_exact


def read_directory(f):
    hdr = HEADER.unpack(read_exact(f, HEADER.size))
    if (hdr[:3] != (b"Q4M5\0\0\0\0", 1, HEADER.size) or not 0 < hdr[3] <= 100_000
            or hdr[4] != ENTRY.size or hdr[7] != os.fstat(f.fileno()).st_size
            or hdr[5] < HEADER.size or hdr[5] % 8 or hdr[5] + ENTRY.size * hdr[3] > hdr[6]
            or hdr[6] % 256 or hdr[6] > hdr[7] or hdr[8] & ~7 or any(hdr[9:])):
        raise ValueError(f"Invalid checkpoint header in {f.name}")
    f.seek(hdr[5])
    entries = {}
    for _ in range(hdr[3]):
        entry = ENTRY.unpack(read_exact(f, ENTRY.size))
        raw, terminator, padding = entry[0].partition(b"\0")
        name = raw.decode()
        rank = entry[10]
        if (not name or not terminator or any(padding) or name in entries or not 0 < rank <= 6
                or not all(entry[1:rank+1]) or any(entry[rank+1:7]) or any(entry[11:]) or entry[7] % 256):
            raise ValueError(f"Bad entry or duplicate name {name}")
        entries[name] = entry
    end = hdr[6]
    for entry in sorted(entries.values(), key=lambda e: e[7]):
        if entry[7] < end or entry[8] == 0 or entry[7] + entry[8] > hdr[7]:
            raise ValueError("Overlapping or truncated checkpoint tensors")
        end = entry[7] + entry[8]
    return hdr, entries


def overlay(kitani, packed, output):
    manifest = json.loads((TOOLS / "kitani_projections.json").read_text())
    projections = {row["name"]: tuple(row["shape"]) for row in manifest}
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "weights"
        shutil.copyfile(packed, stage)
        with kitani.open("rb") as src, stage.open("r+b") as dst:
            a, source = read_directory(src)
            b, tensors = read_directory(dst)
            if (a[:5] != b[:5] or a[8] != 3 or b[8] not in (3, 7)
                    or source.keys() != tensors.keys() or not projections.keys() <= tensors.keys()):
                raise ValueError("Expected compatible interleaved Qwen4 checkpoints with normalized routing")
            digest = hashlib.sha256()
            for name in sorted(tensors):
                left, right = source[name], tensors[name]
                if left[1:7] != right[1:7] or left[10] != right[10]:
                    raise ValueError(f"Shape mismatch in {name}")
                if ".mlp.experts." in name:
                    continue
                if left[8:11] != right[8:11]:
                    raise ValueError(f"Format mismatch in {name}")
                src.seek(left[7])
                dst.seek(right[7])
                if name in projections:
                    shape = projections[name]
                    if right[9:11] != (7, 2) or right[1:3] != shape or right[8] != shape[0] * shape[1] * 9 // 16:
                        raise ValueError(f"Invalid projection {name}")
                    data = read_exact(src, left[8])
                    digest.update(data)
                    dst.write(data)
                else:
                    for off in range(0, left[8], 4 << 20):
                        size = min(4 << 20, left[8] - off)
                        if read_exact(src, size) != read_exact(dst, size):
                            raise ValueError(f"Different non-expert weights in {name}")
            dst.flush()
            os.fsync(dst.fileno())
        os.link(stage, output)
        print(f"Copied {len(projections)} Kitani projections, sorted SHA-256 {digest.hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("kitani", "packed", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    overlay(args.kitani, args.packed, args.output)
