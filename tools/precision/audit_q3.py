"""Independently decode a sample of every expert and compare reconstruction to BF16."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .pack_bf16 import layer_names, read_directory, tensors
else:
    from pack_bf16 import layer_names, read_directory, tensors


def decode(raw):
    """Q3_G64 has half scale/bias followed by 8 little-endian 24-bit words."""
    meta = raw[..., :4].copy().view("<f2").astype(np.float32)
    octets = raw[..., 4:].reshape(*raw.shape[:-1], 8, 3).astype(np.uint32)
    codes = octets[..., 0] | (octets[..., 1] << 8) | (octets[..., 2] << 16)
    shifts = np.arange(0, 24, 3, dtype=np.uint32)
    codes = ((codes[..., None] >> shifts) & 7).reshape(*raw.shape[:-1], 64)
    return codes.astype(np.float32) * meta[..., 0, None] + meta[..., 1, None]


def measure(target, reconstructed, weights):
    x = target.astype(np.float64)
    y = reconstructed.astype(np.float64)
    norm = np.sqrt((x*x).sum(-1) * (y*y).sum(-1))
    cos = np.divide((x*y).sum(-1), norm, out=np.zeros_like(norm), where=norm > 0)
    loss = np.square(x-y)
    result = loss.mean(), (loss*weights[:, None, :]).sum(), cos.mean()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite reconstruction metric")
    return result


def audit(base, target, source, hessian, sample_pairs):
    with base.open("rb") as a, target.open("rb") as b:
        header, entries = read_directory(a)
        if header[8] != 3 or read_directory(b) != (header, entries):
            raise ValueError("Layout mismatch or incompatible base")
    rng = np.random.default_rng(20261211)
    shapes = ((256, 1024, 2048), (256, 2048, 512))
    for layer in range(40):
        names = layer_names(layer)
        shard = source / f"layer{layer}.safetensors"
        offsets = tensors(shard, dict(zip(names, shapes)))
        with np.load(hessian / f"{layer}.npz", allow_pickle=False) as diag:
            counts = diag["counts"]
            for name, kind, shape in zip(names, ("gate", "down"), shapes):
                experts, rows, cols = shape
                entry = entries[name]
                if entry[1:4] != shape or entry[9] != 6 or entry[8] != experts*rows*(cols//64)*28:
                    raise ValueError(f"Not a Q3 expert matrix: {name}")
                # Select different row pairs for each expert. Always include both
                # gate and up, which occupy alternating packed rows.
                groups = rng.random((experts, rows // 2)).argsort(axis=1)[:, :sample_pairs]
                chosen = (groups[..., None] * 2 + np.arange(2)).reshape(experts, -1)
                indices = np.arange(experts)[:, None], chosen
                cpu_rows = (chosen // 2 + chosen % 2 * (rows // 2)) if kind == "gate" else chosen
                bf = np.memmap(shard, "<u2", "r", offset=offsets[name], shape=shape)
                x = (bf[indices[0], cpu_rows].astype("<u4") << 16).view("<f4")
                del bf
                results = []
                for path in (base, target):
                    packed = np.memmap(path, "u1", "r", offset=entry[7], shape=(experts, rows, cols//64, 28))
                    y = decode(packed[indices]).reshape(x.shape)
                    del packed
                    results.append(measure(x, y, diag[kind]))
                old, new = results
                if old[1] <= 0:
                    raise ValueError("No observed activation error")
                yield dict(layer=layer, matrix="gate_up" if kind == "gate" else kind,
                           sampled_rows=chosen.size, routes=int(counts.sum()), unseen=int((counts == 0).sum()),
                           old_mse=old[0], new_mse=new[0], old_weighted=old[1], new_weighted=new[1],
                           old_cosine=old[2], new_cosine=new[2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "target", "source", "hessian"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--sample-pairs", type=int, choices=range(1, 17), default=4)
    args = parser.parse_args()
    for i, row in enumerate(audit(**vars(args))):
        if not i:
            writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
