#!/usr/bin/env python3
"""Fold fitted DFlash2 group biases and optional selector updates into a Q4M5 checkpoint and bind its vocabulary screen."""

import argparse
import hashlib
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile

import numpy as np

from pack_qwen4 import ENTRY, HEADER, read_exact

HIDDEN = 2048
INTERMEDIATE = 6144
GROUP = 64
Q4_G64 = 7
SCREEN_MAGIC = b"Q4DSCR1\0"
DIGEST_BYTES = hashlib.sha256().digest_size
PROJECTIONS = {
    "q": ("self_attn.q_proj.weight", HIDDEN, HIDDEN),
    "o": ("self_attn.o_proj.weight", HIDDEN, HIDDEN),
    "g": ("mlp.gate_proj.weight", INTERMEDIATE, HIDDEN),
    "u": ("mlp.up_proj.weight", INTERMEDIATE, HIDDEN),
    "d": ("mlp.down_proj.weight", HIDDEN, INTERMEDIATE),
}


def apply_selector(checkpoint, entries, offsets, start, end, draft_hash, head_hash):
    keys = {"4d", "projection", "pred", "pred_ids", "succ", "succ_ids", "draft_sha256", "head_sha256"}
    if set(offsets.files) != keys:
        raise ValueError("incomplete joint selector fit")
    for key, expected in (("draft_sha256", draft_hash), ("head_sha256", head_hash)):
        actual = offsets[key]
        if actual.dtype != np.uint8 or actual.shape != (32,) or actual.tobytes() != expected:
            raise ValueError(f"selector binding mismatch for {key}")

    for key, tensor, rows, cols in (("projection", "hidden_projection.weight", 256, HIDDEN),
                                    ("pred", "predecessor_codebook", 248320, 256),
                                    ("succ", "successor_codebook", 248320, 256)):
        name = "candidate_selector." + tensor
        entry = entries.get(name)
        if (entry is None or entry[10] != 2 or entry[1:3] != (rows, cols) or entry[9] != 1
                or entry[8] != rows * cols * 2 or entry[7] < start or entry[7] + entry[8] > end):
            raise ValueError(f"invalid half tensor {name}")
        ids = np.arange(rows) if key == "projection" else offsets[key + "_ids"]
        values = offsets[key]
        if (ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype, np.integer)
                or np.any(ids[1:] <= ids[:-1]) or ids[0] < 0 or ids[-1] >= rows
                or values.shape != (len(ids), cols) or values.dtype != np.dtype("<f2")
                or not np.isfinite(values).all()):
            raise ValueError(f"invalid selector rows for {name}")
        for index, row in zip(ids, values):
            checkpoint.seek(entry[7] + int(index) * cols * 2)
            checkpoint.write(row)


def apply_offsets(checkpoint, offsets, draft_hash=None, head_hash=None):
    checkpoint.seek(0)
    header = HEADER.unpack(read_exact(checkpoint, HEADER.size))
    if not header[0].startswith(b"Q4M5"):
        raise ValueError("expected a Q4M5 draft checkpoint")
    checkpoint.seek(header[5])
    entries = {}
    for _ in range(header[3]):
        entry = ENTRY.unpack(read_exact(checkpoint, ENTRY.size))
        entries[entry[0].split(b"\0", 1)[0].decode()] = entry

    keys = {f"{layer}{site}" for layer in range(5) for site in PROJECTIONS}
    file_bytes = os.fstat(checkpoint.fileno()).st_size
    if not offsets.files or len(set(offsets.files)) != len(offsets.files):
        raise ValueError("expected unique, nonempty offsets")
    if "projection" in offsets.files:
        apply_selector(checkpoint, entries, offsets, checkpoint.tell(), file_bytes, draft_hash, head_hash)
    elif set(offsets.files) - keys:
        raise ValueError("expected bias arrays named by layer (0–4) and projection (q, o, g, u, d)")

    for key in offsets.files:
        if key not in keys:
            continue
        name, rows, cols = PROJECTIONS[key[1]]
        name = f"layers.{key[0]}.{name}"
        entry = entries.get(name)
        stride = cols // 2 + 4 * (cols // GROUP)
        if (entry is None or entry[10] != 2 or entry[1:3] != (rows, cols)
                or entry[9] != Q4_G64 or entry[8] != rows * stride
                or entry[7] < header[5] + header[3] * ENTRY.size
                or entry[7] + entry[8] > file_bytes):
            raise ValueError(f"invalid Q4_G64 tensor {name}")

        deltas = offsets[key]
        if (deltas.shape != (rows, cols // GROUP) or not np.issubdtype(deltas.dtype, np.floating)
                or not np.isfinite(deltas).all()):
            raise ValueError(f"invalid group bias array for {name}")
        for begin in range(0, rows, 256):
            length = min(rows - begin, 256)
            offset = entry[7] + begin * stride
            checkpoint.seek(offset)
            packed = np.frombuffer(read_exact(checkpoint, length * stride), dtype=np.uint8).copy()
            affine = packed.reshape(length, stride)[:, cols // 2:].view("<f2").reshape(length, cols // GROUP, 2)
            with np.errstate(over="ignore", invalid="ignore"):
                biases = affine[:, :, 1].astype(np.float32) + deltas[begin:begin + length].astype(np.float32)
                affine[:, :, 1] = biases.astype(np.float16)
            if not np.isfinite(affine).all():
                raise ValueError(f"nonfinite FP16 affine parameter in {name}")
            checkpoint.seek(offset)
            checkpoint.write(packed)


def pack(draft, screen, offsets, output_draft, output_screen):
    if output_draft.resolve() == output_screen.resolve() or output_draft.exists() or output_screen.exists():
        raise ValueError("outputs must be two distinct new files")
    with (draft.open("rb") as source, screen.open("rb") as catalog,
          np.load(offsets, allow_pickle=False) as deltas,
          NamedTemporaryFile(mode="w+b", dir=output_draft.parent) as patched,
          NamedTemporaryFile(mode="w+b", dir=output_screen.parent) as rebound):
        if read_exact(catalog, len(SCREEN_MAGIC)) != SCREEN_MAGIC:
            raise ValueError("expected a projected draft vocabulary")
        head_hash, draft_hash, payload_hash = (read_exact(catalog, DIGEST_BYTES) for _ in range(3))
        if hashlib.file_digest(source, "sha256").digest() != draft_hash:
            raise ValueError("vocabulary screen is bound to a different draft checkpoint")
        payload = catalog.read()
        if not payload or hashlib.sha256(payload).digest() != payload_hash:
            raise ValueError("vocabulary screen payload checksum mismatch")

        source.seek(0)
        copyfileobj(source, patched)
        patched.flush()
        apply_offsets(patched, deltas, draft_hash, head_hash)
        patched.flush()
        os.fsync(patched.fileno())
        patched.seek(0)
        updated_hash = hashlib.file_digest(patched, "sha256").digest()
        rebound.write(SCREEN_MAGIC + head_hash + updated_hash + payload_hash)
        rebound.write(payload)
        rebound.flush()
        os.fsync(rebound.fileno())

        os.link(patched.name, output_draft)
        try:
            os.link(rebound.name, output_screen)
        except OSError:
            output_draft.unlink()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path, required=True, help="original Q4M5 DFlash2 checkpoint")
    parser.add_argument("--screen", type=Path, required=True, help="Q4DS projected vocabulary bound to the draft")
    parser.add_argument("--offsets", type=Path, required=True, help="NPZ with Q4 group offsets or a joint draft_distill fit")
    parser.add_argument("--output-draft", type=Path, required=True)
    parser.add_argument("--output-screen", type=Path, required=True)
    args = parser.parse_args()
    try:
        pack(args.draft, args.screen, args.offsets, args.output_draft, args.output_screen)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
