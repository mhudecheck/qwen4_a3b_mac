"""Read the offline QDF1 stream. Rows beyond the first rejection are never teachers."""

from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pack_qwen4 import ENTRY, HEADER, read_exact

H, R, G, V = 2048, 256, 96, 248320
RECORD = struct.Struct("<6I")


def cycles(path):
    with path.open("rb") as stream:
        def read(rows, cols, dtype="<f4"):
            data = np.frombuffer(read_exact(stream, rows * cols * 4), dtype=dtype)
            if not np.isfinite(data).all():
                raise ValueError(f"Nonfinite features in {path}")
            return data.reshape(rows, cols)

        while header := stream.read(RECORD.size):
            magic, pos, anchor, k, width, count = RECORD.unpack(header)
            if (magic != 0x31464451 or anchor >= V or not 1 <= count <= width <= k + 1 <= 8
                    or width < 2):
                raise ValueError(f"Invalid collector header in {path}")
            decisions = read(count, 1, "<u4").ravel()
            n = min(k, count)
            target = read(n, H)
            hidden = read(k, H)
            sums = read(k + 1, G)
            dyn = read(k, R)
            query = read(k, R)
            logits = read(k, 16)
            ids = read(k, 16, "<u4")
            if decisions.max() >= V or ids.max() >= V or np.any(np.diff(np.sort(ids), axis=1) == 0):
                raise ValueError(f"Invalid or duplicate token in {path}")
            yield pos, anchor, decisions, width, dict(
                hidden=hidden, cur=sums[1:], lag=sums[:-1], dyn=dyn, query=query, unary=logits, ids=ids,
                target=np.pad(target, ((0, k - n), (0, 0))), causal=np.arange(k) < n, step=np.arange(k))


def dataset(root, examples):
    rows, widths, accepted = [], [], []
    for i, example in enumerate(examples):
        seq = list(cycles(root / f"{i}.bin"))
        tokens = {}
        for pos, anchor, decisions, _, _ in seq:
            if tokens and pos <= max(tokens) - 1:
                raise ValueError("Nonmonotone tape")
            for j, token in enumerate([anchor, *decisions], pos):
                if tokens.setdefault(j, token) != token:
                    raise ValueError("Inconsistent teacher prefix")
        if not seq:
            raise ValueError("Empty tape")
        for pos, _, decisions, width, row in seq:
            k = len(row["ids"])
            gold = np.array([tokens.get(j, V) for j in range(pos + 1, pos + k + 1)])
            row.update(gold=gold, prev=np.r_[tokens[pos], gold[:-1]], cycle=np.full(k, len(rows)),
                       train=np.full(k, example["split"] == "train"))
            rows.append(row)
            widths.append(width - 1)
            accepted.append(len(decisions) - 1)
    data = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
    codes = np.unique(np.concatenate([data[key].ravel() for key in ("prev", "gold", "ids")] + [[V]]))
    for key in ("prev", "gold", "ids"):
        data[key] = np.searchsorted(codes, data[key])
    return data, codes, np.array(widths), np.array(accepted)


class Checkpoint:
    def __init__(self, path):
        self.path = path
        self.entries = {}
        with path.open("rb") as stream:
            header = HEADER.unpack(read_exact(stream, HEADER.size))
            if not header[0].startswith(b"Q4M5"):
                raise ValueError("Expected Q4M5 checkpoint")
            stream.seek(header[5])
            for _ in range(header[3]):
                entry = ENTRY.unpack(read_exact(stream, ENTRY.size))
                self.entries[entry[0].split(b"\0")[0].decode()] = entry

    def read(self, name, shape, q4=False):
        entry = self.entries[name]
        physical = (shape[0], shape[1] * 9 // 16) if q4 else shape
        dtype = np.dtype("u1" if q4 else "<f2")
        if (entry[1:1 + entry[10]] != shape or entry[9] != (7 if q4 else 1)
                or entry[8] != np.prod(physical) * dtype.itemsize):
            raise ValueError(f"Unexpected format for {name}")
        return np.memmap(self.path, dtype=dtype, mode="r", offset=entry[7], shape=physical)
