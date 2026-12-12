#!/usr/bin/env python3
"""Replace selected routed layers directly from BF16 and real activation diagonals."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kitani import read_directory
from policy import policy
from pack_qwen4 import ENTRY, HEADER, align, read_exact, unique_object

DTYPE = {2: 9, 3: 6, 4: 8}
GATE, DOWN = "gate_up_proj", "down_proj"


def layer_names(layer):
    prefix = f"model.language_model.layers.{layer}.mlp.experts."
    return prefix + GATE, prefix + DOWN


def row_bytes(cols, bits):
    group = 128 if bits == 4 else 64
    if cols % group:
        raise ValueError("unaligned expert width")
    return cols * bits // 8 + cols // group * 4


def kernel(tmp, *, scalar=False):
    library = tmp / ("bf16_gsq_scalar.dylib" if scalar else "bf16_gsq.dylib")
    flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
    if scalar:
        flags.append("-DBF16_GSQ_SCALAR")
    if sys.platform == "darwin":
        sdk = Path(subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip())
        current = sdk.parent / "MacOSX.sdk"
        flags += ["-isysroot", str(current if current.is_dir() else sdk)]
    subprocess.run(["clang++", "-std=c++20", "-O3", "-ffp-contract=off", *flags,
                    str(HERE / "bf16_gsq.cpp"), "-o", str(library)], check=True)
    fn = ctypes.CDLL(str(library)).pack_bf16_gsq
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint] * 3 + [ctypes.c_bool]
    fn.restype = ctypes.c_bool
    return fn


def quantize(fn, src, diag, bits, gate_up):
    if (src.dtype != np.dtype("<u2") or src.ndim != 2 or not src.flags.c_contiguous
            or not src.flags.aligned or bits not in DTYPE or 0 in src.shape):
        raise ValueError("invalid BF16 expert matrix")
    rows, cols = src.shape
    weights = np.require(diag, dtype="<f4", requirements=["C", "A"])
    if weights.shape != (cols,):
        raise ValueError("expected one Hessian entry per input channel")
    out = np.empty((rows, row_bytes(cols, bits)), dtype="u1")
    if not fn(src.ctypes.data, weights.ctypes.data, out.ctypes.data, rows, cols, bits, gate_up):
        raise ValueError("invalid BF16 weight, Hessian mass or gate/up shape")
    return out


def quantized_experts(pool, jobs, fn, shard, offset, shape, diag, bits, gate_up):
    """Stream packed experts in index order with at most 2*jobs queued."""
    experts, rows, cols = shape
    stride = 2 * rows * cols

    def convert(i):
        # Scope each mapping to one conversion. A full gate/up mapping can
        # otherwise keep 1 GiB in the packer's resident set until the last ID.
        data = np.memmap(shard, dtype="<u2", mode="r", offset=offset + i * stride, shape=(rows, cols))
        return quantize(fn, data, diag[i], bits, gate_up)

    # Refill the queue continuously. Waiting for the slowest worker at every
    # batch boundary leaves the faster cores idle on mixed-core CPUs.
    window = min(experts, 2 * jobs)
    pending = deque(pool.submit(convert, i) for i in range(window))
    for i in range(window, experts):
        chunk = pending.popleft().result()
        pending.append(pool.submit(convert, i))
        yield chunk
    while pending:
        yield pending.popleft().result()


def tensors(path, expected):
    """Accept standalone layer shards with an exact, gapless BF16 payload."""
    with path.open("rb") as f:
        size, = struct.unpack("<Q", read_exact(f, 8))
        if not 2 <= size <= 1 << 20:
            raise ValueError("invalid safetensors header size")
        data = json.loads(read_exact(f, size), object_pairs_hook=unique_object)
        data.pop("__metadata__", None)
        if data.keys() != expected.keys():
            raise ValueError(f"expected the two routed BF16 tensors in {path}")
        cursor = 0
        offsets = {}
        for key, rec in sorted(data.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            start, end = rec["data_offsets"]
            if (rec["dtype"] != "BF16" or rec["shape"] != list(expected[key])
                    or type(start) is not int or type(end) is not int or start != cursor
                    or end - start != 2 * math.prod(expected[key])):
                raise ValueError(f"invalid BF16 shape, dtype or bounds for {key}")
            offsets[key] = 8 + size + start
            cursor = end
        if os.fstat(f.fileno()).st_size != 8 + size + cursor:
            raise ValueError("truncated or trailing BF16 data")
        return offsets


def hessians(path, experts, hidden, intermediate, bits):
    result = []
    group = 128 if bits == 4 else 64
    with np.load(path, allow_pickle=False) as archive:
        for key, cols in (("gate", hidden), ("down", intermediate)):
            h = archive[key]
            if (h.shape != (experts, cols) or not np.issubdtype(h.dtype, np.floating)
                    or not np.isfinite(h).all() or np.any(h < 0)):
                raise ValueError(f"invalid {key} activation diagonal in {path}")
            # For a group that saw no routes, use the pooled activation
            # diagonal from this same layer. Never substitute unit weights.
            h = h.astype(np.float64).reshape(experts, -1, group)
            pooled = h.sum(0)
            if not np.isfinite(pooled).all() or np.any(pooled.max(-1) <= 0):
                raise ValueError(f"no calibration data in a {key} group")
            missing = h.max(-1) == 0
            h[missing] = pooled[np.where(missing)[1]]
            print(f"{path.name} {key} pooled groups {missing.sum()}/{missing.size}", flush=True)
            result.append((h / h.max(-1, keepdims=True)).reshape(experts, cols).astype("<f4"))
    return result


def pack(base, source, hessian, layers, output, jobs, verification=None, *, geometry=(40, 256, 2048, 512)):
    policy(layers, verification)
    depth, experts, hidden, intermediate = geometry
    if output.exists() or not 1 <= jobs <= 16:
        raise ValueError("expected a new output and 1..16 workers")
    if max(layers) >= depth:
        raise ValueError("layer outside model")
    with base.open("rb") as src:
        hdr, entries = read_directory(src)
        if hdr[8] != 3:
            raise ValueError("expected normalized interleaved base without global FWHT")
        replace = {}
        for layer in range(depth):
            names = layer_names(layer)
            shapes = ((experts, 2 * intermediate, hidden), (experts, hidden, intermediate))
            for name, shape in zip(names, shapes):
                e = entries[name]
                if (e[10] != 3 or e[1:4] != shape or e[9] != DTYPE[3]
                        or e[8] != shape[0] * shape[1] * row_bytes(shape[2], 3)):
                    raise ValueError(f"expected a uniform Q3 base for {name}")
            if layer in layers:
                shard = source / f"layer{layer}.safetensors"
                offsets = tensors(shard, dict(zip(names, shapes)))
                for index, name in enumerate(names):
                    replace[name] = (layer, index, shard, offsets[name])
        cursor = hdr[6]
        layout = {}
        for name, entry in sorted(entries.items(), key=lambda kv: kv[1][7]):
            record = list(entry)
            record[7] = align(cursor, 16384)
            if name in replace:
                bits = layers[replace[name][0]]
                record[8] = experts * entry[2] * row_bytes(entry[3], bits)
                record[9] = DTYPE[bits]
            cursor = record[7] + record[8]
            layout[name] = record
        with tempfile.TemporaryDirectory(dir=output.parent) as root, ThreadPoolExecutor(jobs) as pool:
            tmp = Path(root)
            fn = kernel(tmp)
            staged = tmp / "weights"
            with staged.open("w+b") as dst:
                dst.write(HEADER.pack(*hdr[:7], cursor, *hdr[8:]))
                dst.seek(hdr[5])
                for name in entries:
                    dst.write(ENTRY.pack(*layout[name]))
                cached_layer = None
                for name, record in layout.items():
                    dst.seek(record[7])
                    if name not in replace:
                        src.seek(entries[name][7])
                        for pos in range(0, record[8], 4 << 20):
                            dst.write(read_exact(src, min(4 << 20, record[8] - pos)))
                    else:
                        layer, index, shard, offset = replace[name]
                        bits = layers[layer]
                        # The two tensors are adjacent in normal Q4M5 files.
                        # Retain only the most recent layer's diagonals.
                        if layer != cached_layer:
                            diagonals = hessians(hessian / f"{layer}.npz", experts, hidden, intermediate, bits)
                            cached_layer = layer
                        digest = hashlib.sha256()
                        for chunk in quantized_experts(pool, jobs, fn, shard, offset, record[1:4],
                                                       diagonals[index], bits, index == 0):
                            dst.write(chunk)
                            digest.update(chunk)
                        print(f"{name} BF16 -> Q{bits} {digest.hexdigest()}", flush=True)
                    if dst.tell() != record[7] + record[8]:
                        raise ValueError(f"wrong output length for {name}")
                dst.flush()
                os.fsync(dst.fileno())
                dst.seek(0)
                read_directory(dst)
            os.link(staged, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "source", "hessian", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--layers", nargs="+", required=True, help="e.g. 0=q3 17=q4")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--verification", type=Path)
    args = parser.parse_args()
    try:
        assignments = {}
        for arg in args.layers:
            layer, fmt = arg.split("=")
            if int(layer) in assignments or fmt not in ("q2", "q3", "q4"):
                raise ValueError(f"duplicate or invalid assignment {arg}")
            assignments[int(layer)] = int(fmt[1])
        report = json.loads(args.verification.read_text(), object_pairs_hook=unique_object) if args.verification else None
        pack(args.base, args.source, args.hessian, assignments, args.output, args.jobs, report)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
