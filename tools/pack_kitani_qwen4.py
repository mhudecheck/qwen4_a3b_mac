#!/usr/bin/env python3
"""Build Kitani's text checkpoint from the reference hybrid pack and pinned BF16 projections."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from download_pack_mtp import _build_opener, _fetch_range
from pack_qwen4 import ENTRY, HEADER


ROOT = Path(__file__).resolve().parents[1]
MODEL = "kitaniai/Qwen4-35B-A3B-Uncensored"
REVISION = "850b985a8b6cdad6f2637dcffaa2f8d1dd6e8ce9"
BASE_SHA256 = "7223d3b845f6a3a99a34ad974498e32e6fa6c3418f5f73a7504d51ef5eba0bba"
PACK_NAME = "qwen4_a3b_kitani_uncensored_hybrid_q3e.q4m5"


def quantize_projection(raw, shape):
    """Encode BF16 matrix rows as Q4_G64 nibbles followed by FP16 scale/bias pairs."""
    rows, width = shape
    if width % 64 or len(raw) != rows * width * 2:
        raise ValueError(f"invalid BF16 projection size for {shape}")
    bits = np.frombuffer(raw, dtype="<u2").astype("<u4") << 16
    values = bits.view("<f4").reshape(rows, width // 64, 64)
    lo, hi = values.min(axis=2), values.max(axis=2)
    with np.errstate(over="raise", invalid="raise"):
        scale = ((hi - lo) / 15).astype("<f2")
        bias = lo.astype("<f2")
        if not np.isfinite(scale).all() or not np.isfinite(bias).all():
            raise ValueError("nonfinite projection")
        norm = values - bias[..., None]
        np.divide(norm, scale[..., None], out=norm, where=scale[..., None] != 0)
        norm[scale == 0] = 0
        codes = np.floor(np.clip(norm, 0, 15) + 0.5).astype("u1")
    packed = (codes[..., ::2] | (codes[..., 1::2] << 4)).reshape(rows, -1)
    params = np.stack((scale, bias), axis=-1).view("u1").reshape(rows, -1)
    return np.concatenate((packed, params), axis=1).tobytes()


def pack(base, output, shard_dir):
    manifest = json.loads(Path(__file__).with_name("kitani_projections.json").read_text())
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    opener = _build_opener()
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "weights"
        shutil.copyfile(base, staged)
        with staged.open("r+b") as f:
            digest = hashlib.sha256()
            for block in iter(lambda: f.read(8 << 20), b""):
                digest.update(block)
            if digest.hexdigest() != BASE_SHA256:
                raise ValueError("expected the reference hybrid Q3 expert pack from docs/BENCHMARKS.md")
            f.seek(0)
            header = HEADER.unpack(f.read(HEADER.size))
            f.seek(header[5])
            entries = {}
            for _ in range(header[3]):
                entry = ENTRY.unpack(f.read(ENTRY.size))
                entries[entry[0].split(b"\0", 1)[0].decode()] = entry
            for row in manifest:
                name, shape, start = row["name"], row["shape"], row["offset"]
                entry = entries[name]
                if entry[9:11] != (7, 2) or entry[1:3] != tuple(shape):
                    raise ValueError(f"incompatible Q4_G64 destination for {name}")
                size = 2 * math.prod(shape)
                shard = f'model-{row["shard"]:05}-of-00033.safetensors'
                if shard_dir:
                    with (shard_dir / shard).open("rb") as src:
                        src.seek(start)
                        raw = src.read(size)
                else:
                    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{shard}?offset={start}"
                    raw = _fetch_range(opener, url, start, start + size - 1, None)
                if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                    raise ValueError(f"Kitani source hash mismatch for {name}")
                data = quantize_projection(raw, shape)
                if len(data) != entry[8]:
                    raise ValueError(f"packed size mismatch for {name}")
                f.seek(entry[7])
                f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(staged, output)
    print(f"Packed {len(manifest)} Kitani projections into {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "models/qwen4_a3b_hybrid_q3e.q4m5")
    parser.add_argument("--output", type=Path, default=ROOT / "models" / PACK_NAME)
    parser.add_argument("--shard-dir", type=Path, help="use locally downloaded Kitani safetensors")
    args = parser.parse_args()
    try:
        pack(args.base, args.output, args.shard_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
