#!/usr/bin/env python3
"""Fit and pack a projected vocabulary from native DFlash2 head activations."""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from pack_qwen4 import ENTRY, HEADER, read_exact

HIDDEN = 2048
RANK = 256
VOCAB = 248320
GROUP = 64
ROW_BYTES = HIDDEN // 2 + HIDDEN // 16


def target_head(path):
    with path.open("rb") as file:
        header = HEADER.unpack(read_exact(file, HEADER.size))
        if not header[0].startswith(b"Q4M5"):
            raise ValueError("Expected a Q4M5 target checkpoint")
        file.seek(header[5])
        for _ in range(header[3]):
            entry = ENTRY.unpack(read_exact(file, ENTRY.size))
            if entry[0].split(b"\0", 1)[0] != b"lm_head.weight":
                continue
            if entry[10] != 2 or entry[1:3] != (VOCAB, HIDDEN) or entry[9] != 7:
                raise ValueError("Expected original Q4_G64 vocabulary weights")
            return np.memmap(path, mode="r", dtype=np.uint8, offset=entry[7], shape=(VOCAB, ROW_BYTES))
    raise ValueError("Could not find the target vocabulary weights")


def decode_rows(rows):
    affine = rows[:, HIDDEN // 2:].copy().view("<f2").reshape(-1, HIDDEN // GROUP, 2).astype(np.float32)
    values = np.empty((len(rows), HIDDEN), dtype=np.int8)
    values[:, ::2] = rows[:, :HIDDEN // 2] & 15
    values[:, 1::2] = rows[:, :HIDDEN // 2] >> 4
    scale = affine[:, :, 0, None]
    bias = (affine[:, :, 1] + 8 * affine[:, :, 0]).astype(np.float16).astype(np.float32)
    decoded = (values.reshape(-1, HIDDEN // GROUP, GROUP) - 8) * scale + bias[:, :, None]
    return decoded.astype(np.float16).astype(np.float32).reshape(-1, HIDDEN)


def fit_basis(activations):
    import mlx.core as mx

    data = np.load(activations, mmap_mode="r", allow_pickle=False)
    if data.ndim < 2 or data.shape[-1] != HIDDEN:
        raise ValueError(f"Expected an activation array ending in {HIDDEN} channels")
    rows = np.array(data.reshape(-1, HIDDEN), dtype=np.float32)
    if len(rows) < RANK or not np.isfinite(rows).all():
        raise ValueError(f"At least {RANK} finite activation rows are required")
    rms = np.linalg.norm(rows, axis=1, keepdims=True)
    rows = rows / np.maximum(rms, 1e-5) * np.sqrt(HIDDEN)
    mean = rows.mean(axis=0, dtype=np.float32)
    centered = mx.array(rows - mean)
    covariance = np.array((centered.T @ centered) / len(rows))
    _, vectors = np.linalg.eigh(covariance)
    return mean, np.ascontiguousarray(vectors[:, -RANK:][:, ::-1])


def pack(target, draft, activations, output):
    import mlx.core as mx

    head = target_head(target)
    head_hash = hashlib.sha256(head).digest()
    with draft.open("rb") as stream:
        draft_hash = hashlib.file_digest(stream, "sha256").digest()
    mean, basis = fit_basis(activations)
    mx_basis = mx.array(basis)
    mx_mean = mx.array(mean)
    mean_projection = mean @ basis
    ids = np.random.default_rng(73401).permutation(VOCAB).astype("<u4")
    offsets = np.empty(VOCAB, dtype="<f4")
    magic = b"Q4DSCR1\0"
    with NamedTemporaryFile(mode="w+b", dir=output.parent) as stream:
        stream.write(magic + head_hash + draft_hash + bytes(32))
        digest = hashlib.sha256()

        def write(data):
            stream.write(data)
            digest.update(data)

        write(basis.T.astype("<f2").tobytes())
        for start in range(0, VOCAB, 4096):
            order = ids[start:start + 4096]
            weights = mx.array(decode_rows(head[order]))
            coefficients = (weights @ mx_basis).astype(mx.float16)
            packed, scales, biases = mx.quantize(coefficients, group_size=GROUP, bits=4)
            words = np.array(packed, dtype="<u4").view(np.uint8).reshape(len(order), RANK // 2)
            affine = np.stack([np.array(scales), np.array(biases)], axis=-1).astype("<f2")
            write(np.concatenate([words, affine.view(np.uint8).reshape(len(order), -1)], axis=1).tobytes())
            offsets[start:start + len(order)] = np.array(weights @ mx_mean) - np.array(coefficients, dtype=np.float32) @ mean_projection
        write(offsets.tobytes())
        write(ids.tobytes())
        stream.seek(len(magic) + len(head_hash) + len(draft_hash))
        stream.write(digest.digest())
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Q4M5 target checkpoint")
    parser.add_argument("--draft", type=Path, required=True, help="DFlash2 checkpoint used to collect activations")
    parser.add_argument("--activations", type=Path, required=True, help="NumPy array of training-only draft head inputs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pack(args.weights, args.draft, args.activations, args.output)
