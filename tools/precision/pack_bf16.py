#!/usr/bin/env python3
"""CPU primitives for the uniform Q3_G64 packer and checkpoint audit."""

from collections import deque
import ctypes
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pack_qwen4 import ENTRY, HEADER, align, read_exact, unique_object

DTYPE = {3: 6}
GATE, DOWN = "gate_up_proj", "down_proj"


def read_directory(f):
    hdr = HEADER.unpack(read_exact(f, HEADER.size))
    if (hdr[:3] != (b"Q4M5\0\0\0\0", 1, HEADER.size) or not 0 < hdr[3] <= 100_000
            or hdr[4] != ENTRY.size or hdr[7] != os.fstat(f.fileno()).st_size
            or hdr[5] < HEADER.size or hdr[5] % 8 or hdr[5] + ENTRY.size * hdr[3] > hdr[6]
            or hdr[6] % 256 or hdr[6] > hdr[7] or hdr[8] & ~3 or any(hdr[9:])):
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


def layer_names(layer):
    prefix = f"model.language_model.layers.{layer}.mlp.experts."
    return prefix + GATE, prefix + DOWN


def row_bytes(cols, bits):
    if bits != 3 or cols <= 0 or cols % 64:
        raise ValueError("expected Q3_G64 expert rows")
    return cols // 64 * 28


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
    if bits != 3:
        raise ValueError("expected Q3_G64")
    group = 64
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
