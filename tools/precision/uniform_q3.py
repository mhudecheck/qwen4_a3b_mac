"""Pack every routed expert from BF16, keeping all Q3 offsets and other bytes intact."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from pack_bf16 import (DTYPE, hessians, kernel, layer_names, quantized_experts,
                       read_directory, read_exact, row_bytes, tensors)


def remaining_ranges(entries, names, size):
    """All bytes that must remain unchanged, including header and padding."""
    start = 0
    for offset, count in sorted(entries[name][7:9] for name in names):
        if offset < start or offset + count > size:
            raise ValueError("overlapping or out-of-range expert tensors")
        if offset > start:
            yield start, offset
        start = offset + count
    if start < size:
        yield start, size


def preserve(src, dst, ranges, verify=False):
    digest = hashlib.sha256()
    for start, end in ranges:
        src.seek(start)
        dst.seek(start)
        while start < end:
            data = read_exact(src, min(end - start, 4 << 20))
            digest.update(data)
            if verify:
                if data != read_exact(dst, len(data)):
                    raise ValueError("non-expert bytes changed")
            else:
                dst.write(data)
            start += len(data)
    return digest.hexdigest()


def ready_layers(source, depth, wait_seconds):
    # fetch_layer publishes only after receiving every range of a shard.
    pending = set(range(depth))
    while pending:
        deadline = time.monotonic() + wait_seconds
        while True:
            available = [i for i in sorted(pending) if (source / f"layer{i}.safetensors").is_file()]
            if available:
                break
            if time.monotonic() >= deadline:
                raise FileNotFoundError(f"missing BF16 layers {sorted(pending)}")
            time.sleep(1)
        for i in available:
            pending.remove(i)
            yield i


def uniform(base, source, hessian, output, jobs, wait_seconds=0, *, geometry=(40, 256, 2048, 512)):
    if output.exists() or not 1 <= jobs <= 16 or wait_seconds < 0:
        raise ValueError("expected a new output, 1..16 workers and nonnegative wait")
    depth, experts, hidden, mid = geometry
    shapes = ((experts, 2 * mid, hidden), (experts, hidden, mid))
    rows = {}
    with base.open("rb") as src, tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        header, entries = read_directory(src)
        if header[8] != 3:
            raise ValueError("requires unrotated interleaved Q3 with normalized top-k")
        for i in range(depth):
            if not (hessian / f"{i}.npz").is_file():
                raise FileNotFoundError(f"missing activation data for layer {i}")
            for name, shape in zip(layer_names(i), shapes):
                record = entries[name]
                size = experts * shape[1] * row_bytes(shape[2], 3)
                if record[10] != 3 or record[9] != DTYPE[3] or record[1:4] != shape or record[8] != size:
                    raise ValueError(f"unexpected Q3 layout for {name}")
                rows[name] = shape
        ranges = list(remaining_ranges(entries, rows, header[7]))
        staged = Path(tmp) / "weights"
        fn = kernel(Path(tmp))
        with staged.open("w+b") as dst, ThreadPoolExecutor(jobs) as pool:
            dst.truncate(header[7])
            unchanged = preserve(src, dst, ranges)
            packed = {}
            for i in ready_layers(source, depth, wait_seconds):
                start = time.monotonic()
                shard = source / f"layer{i}.safetensors"
                names = layer_names(i)
                offsets = tensors(shard, {name: rows[name] for name in names})
                diagonals = hessians(hessian / f"{i}.npz", experts, hidden, mid, 3)
                with shard.open("rb") as bf:
                    source_sha = hashlib.file_digest(bf, "sha256").hexdigest()
                for j, name in enumerate(names):
                    offset, count = entries[name][7:9]
                    dst.seek(offset)
                    digest = hashlib.sha256()
                    for chunk in quantized_experts(pool, jobs, fn, shard, offsets[name], rows[name],
                                                   diagonals[j], 3, j == 0):
                        dst.write(chunk)
                        digest.update(chunk)
                    if dst.tell() != offset + count:
                        raise ValueError(f"short write for {name}")
                    packed[name] = digest.hexdigest()
                print(json.dumps(dict(layer=i, bf16=source_sha, gate=packed[names[0]],
                                      down=packed[names[1]], seconds=round(time.monotonic()-start, 3))), flush=True)
            dst.flush()
            os.fsync(dst.fileno())
            dst.seek(0)
            if read_directory(dst) != (header, entries) or packed.keys() != rows.keys():
                raise ValueError("wrong directory or incomplete coverage")
            if preserve(src, dst, ranges, verify=True) != unchanged:
                raise ValueError("base changed during conversion")
            for name, expected in packed.items():
                offset, count = entries[name][7:9]
                dst.seek(offset)
                digest = hashlib.sha256()
                while count:
                    data = read_exact(dst, min(count, 4 << 20))
                    digest.update(data)
                    count -= len(data)
                if digest.hexdigest() != expected:
                    raise ValueError(f"readback mismatch for {name}")
            print(json.dumps(dict(unchanged=unchanged, tensors=len(packed), bytes=header[7])), flush=True)
        os.link(staged, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "source", "hessian", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--wait-seconds", type=int, default=0, help="Maximum wait for the next complete shard")
    args = parser.parse_args()
    uniform(**vars(args))
