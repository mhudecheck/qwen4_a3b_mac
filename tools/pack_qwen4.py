#!/usr/bin/env python3
"""Stream indexed HF safetensors into the Q4M5 and Engram v1 wire formats."""

import argparse
from array import array
from contextlib import ExitStack
from functools import lru_cache
from itertools import accumulate
import json
import math
import os
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile

INDEX = "model.safetensors.index.json"
EMBED = "model.language_model.layers.1.ple.ple_embedding."
SHARDS = [f"{EMBED}ngram_embedding.shard_{i}.weight" for i in range(128)]
META = [EMBED + suffix for suffix in (
    "ngram_heads_vocab_sizes", "ngram_heads_offsets", "layer_multipliers")]
DTYPES = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8}
FORMATS = {"fp16": 1, "q4-block32": 4, "int4-tile": 5}
HEADER = struct.Struct("<8sIIIIQQQI3I")
ENTRY = struct.Struct("<160s6QQQII3Q")
ENGRAM = struct.Struct("<8s12IQ16Q16Q3Q21Q")
PAGE = 4096
ENGRAM_Q4_ROW_BYTES = 4 * 18
ENGRAM_COMPACT_ROWS = 1
assert (HEADER.size, ENTRY.size, ENGRAM.size) == (64, 256, 512)


def align(n, a):
    return (n + a - 1) // a * a


def read_exact(f, size):
    data = f.read(size)
    if len(data) != size:
        raise ValueError(f"short read in {f.name}")
    return data


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


class Checkpoint:
    def __init__(self, root, index):
        self.root = root.resolve()
        with index.open("rb") as f:
            self.weights = json.load(f, object_pairs_hook=unique_object)["weight_map"]
        if not isinstance(self.weights, dict) or not self.weights:
            raise ValueError("index has no weight_map")
        self.metadata = {}
        self.file = None

    def close(self):
        if self.file is not None:
            self.file.close()

    def select(self, name):
        relative = self.weights[name]
        if not isinstance(relative, str):
            raise ValueError(f"invalid shard path for {name}")
        path = (self.root / relative).resolve()
        if self.root not in path.parents:
            raise ValueError(f"shard path escapes checkpoint directory: {relative}")
        if self.file is None or self.file.name != str(path):
            self.close()
            self.file = path.open("rb")
        if path not in self.metadata:
            f = self.file
            n = struct.unpack("<Q", read_exact(f, 8))[0]
            if not 2 <= n <= 100_000_000:
                raise ValueError(f"invalid safetensors header size in {path}")
            obj = json.loads(read_exact(f, n), object_pairs_hook=unique_object)
            if not isinstance(obj, dict):
                raise ValueError(f"invalid safetensors header in {path}")
            data_size = os.fstat(f.fileno()).st_size - 8 - n
            spans = []
            for key, record in obj.items():
                if key == "__metadata__":
                    continue
                if not isinstance(record, dict):
                    raise ValueError(f"invalid metadata for {key}")
                start, end = record["data_offsets"]
                if type(start) is not int or type(end) is not int or not 0 <= start <= end <= data_size:
                    raise ValueError(f"invalid safetensors offsets for {key}")
                spans.append((start, end))
            cursor = 0
            for start, end in sorted(spans):
                if start != cursor:
                    raise ValueError(f"overlapping or missing safetensors bytes in {path}")
                cursor = end
            if cursor != data_size:
                raise ValueError(f"unexpected trailing bytes in {path}")
            self.metadata[path] = (8 + n, obj)
        offset, obj = self.metadata[path]
        rec = obj[name]
        shape, dtype = rec["shape"], rec["dtype"]
        if (not isinstance(shape, list) or not 1 <= len(shape) <= 6 or
                any(type(d) is not int or not 0 < d < 2**64 for d in shape) or dtype not in DTYPES):
            raise ValueError(f"invalid shape or unsupported dtype for {name}")
        start, end = rec["data_offsets"]
        if end - start != math.prod(shape) * DTYPES[dtype]:
            raise ValueError(f"invalid safetensors tensor size for {name}")
        self.file.seek(offset + start)
        return self.file, shape, dtype


@lru_cache(maxsize=65536)
def bf16_to_float(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


@lru_cache(maxsize=65536)
def bf16_to_half_bits(bits):
    return struct.unpack("<H", finite_half(bf16_to_float(bits)))[0]


def finite_half(x):
    if not math.isfinite(x):
        raise ValueError("nonfinite weight")
    return struct.pack("<e", x)


def values(raw, dtype):
    if dtype == "BF16":
        return [bf16_to_float(bits) for (bits,) in struct.iter_unpack("<H", raw)]
    return [x for (x,) in struct.iter_unpack("<e" if dtype == "F16" else "<f", raw)]


def q4(v):
    # Choose the best asymmetric signed range for each block; quantize against
    # the *stored* (rounded) scale, including FP16 scale underflow to zero.
    if not all(map(math.isfinite, v)):
        raise ValueError("nonfinite weight")
    scale = finite_half(max(0.0, max(v) / 7, -min(v) / 8))
    s = struct.unpack("<e", scale)[0]
    packed = bytearray(16)
    if s:
        for i, x in enumerate(v):
            n = max(-8, min(7, round(x / s))) & 15
            packed[i // 2] |= n << (4 * (i % 2))
    return scale + packed


def pack_tensor(out, source, shape, dtype, encoding):
    if dtype == "I64":
        raise ValueError("unexpected integer weight")
    width = DTYPES[dtype]
    k = shape[-1]
    if encoding == "fp16":
        left = math.prod(shape)
        while left:
            count = min(left, 1 << 18)
            raw = read_exact(source, count * width)
            if dtype == "BF16":
                result = array("H", (bf16_to_half_bits(x) for (x,) in struct.iter_unpack("<H", raw)))
                if sys.byteorder != "little":
                    result.byteswap()
                out.write(result.tobytes())
            elif dtype == "F16":
                if any(bits & 0x7c00 == 0x7c00 for (bits,) in struct.iter_unpack("<H", raw)):
                    raise ValueError("nonfinite weight")
                out.write(raw)
            else:
                out.write(b"".join(finite_half(x) for x in values(raw, dtype)))
            left -= count
    elif encoding == "q4-block32":
        for _ in range(math.prod(shape[:-1])):
            v = values(read_exact(source, k * width), dtype)
            out.write(b"".join(q4(v[i:i + 32]) for i in range(0, k, 32)))
    else:
        if len(shape) < 2:
            raise ValueError("INT4_TILE requires [..., N, K]")
        n = shape[-2]
        zero = bytes(18)
        for _ in range(math.prod(shape[:-2])):
            for y in range(0, n, 32):
                rows = [values(read_exact(source, k * width), dtype) for _ in range(min(32, n - y))]
                for x in range(0, k, 32):
                    blocks = [q4(row[x:x + 32]) for row in rows] + [zero] * (32 - len(rows))
                    out.write(b"".join(b[:2] for b in blocks) + b"".join(b[2:] for b in blocks))


def pack_weights(out, checkpoint, norm_topk, expert_format):
    keys = sorted(k for k in checkpoint.weights if k == "lm_head.weight" or (
        k.startswith(("model.language_model.", "mtp.")) and not k.startswith(EMBED)))
    if not keys:
        raise ValueError("no text tensors to convert")
    data_start = align(HEADER.size + len(keys) * ENTRY.size, 256)
    out.seek(data_start)
    entries = []
    for name in keys:
        key = name.encode("utf-8")
        if not 0 < len(key) < 160 or b"\0" in key:
            raise ValueError(f"invalid tensor name: {name!r}")
        try:
            source, shape, dtype = checkpoint.select(name)
            encoding = expert_format if name.endswith((".experts.down_proj", ".experts.gate_up_proj")) else "fp16"
            if encoding == "fp16":
                size = 2 * math.prod(shape)
            else:
                rows = math.prod(shape[:-1])
                if encoding == "int4-tile":
                    if len(shape) < 2:
                        raise ValueError("INT4_TILE requires [..., N, K]")
                    rows = math.prod(shape[:-2]) * align(shape[-2], 32)
                size = rows * (align(shape[-1], 32) // 32) * 18
            start = align(out.tell(), 256)
            if start + size >= 2**64:
                raise ValueError("packed tensor end exceeds Q4M5 uint64 range")
            out.seek(start)
            pack_tensor(out, source, shape, dtype, encoding)
            if out.tell() - start != size:
                raise ValueError("packed tensor size does not match shape and encoding")
            entries.append(ENTRY.pack(key, *shape, *([0] * (6 - len(shape))), start,
                                      size, FORMATS[encoding], len(shape), 0, 0, 0))
        except (ValueError, KeyError, OverflowError, struct.error) as error:
            raise ValueError(f"{name}: {error}") from error
    end = out.tell()
    out.seek(0)
    out.write(HEADER.pack(b"Q4M5\0\0\0\0", 1, HEADER.size, len(keys), ENTRY.size,
                          HEADER.size, data_start, end, int(norm_topk), 0, 0, 0))
    out.writelines(entries)


def prime(v):
    return v >= 2 and all(v % i for i in range(2, math.isqrt(v) + 1))


def pack_engram(out, checkpoint, legacy_pages=False):
    metadata = []
    for name, size in zip(META, (16, 16, 3)):
        source, shape, dtype = checkpoint.select(name)
        if math.prod(shape) != size or dtype != "I64":
            raise ValueError(f"invalid Engram metadata: {name}")
        metadata.append(struct.unpack(f"<{size}q", read_exact(source, size * 8)))
    primes, offsets, multipliers = metadata
    if (any(not 2 <= x <= 2**31 or not prime(x) for x in primes) or
            list(offsets) != [0, *accumulate(primes[:-1])] or
            any(x <= 0 or x % 2 == 0 or x > (2**63 - 1) // 248320 for x in multipliers)):
        raise ValueError("invalid Engram primes, offsets, or multipliers")
    total = sum(primes)
    if {k for k in checkpoint.weights if k.startswith(EMBED)} != set(SHARDS + META):
        raise ValueError("expected the 128 numbered Engram shards and three metadata tensors")
    first_row = PAGE if legacy_pages else ENGRAM.size
    stride = PAGE if legacy_pages else ENGRAM_Q4_ROW_BYTES
    flags = 0 if legacy_pages else ENGRAM_COMPACT_ROWS
    header = ENGRAM.pack(b"ENGRAM\0\0", 1, ENGRAM.size, stride, FORMATS["q4-block32"], 2, 248320, 248044,
                         16, 128, 3, 8, flags, first_row + total * stride, *primes,
                         *(first_row + row * stride for row in offsets), *multipliers, *([0] * 21))
    out.write(header.ljust(first_row, b"\0"))
    row = 0
    for name in SHARDS:  # Numeric order, not lexicographic order of the index keys.
        source, shape, dtype = checkpoint.select(name)
        if len(shape) != 2 or shape[1] != 128 or dtype == "I64":
            raise ValueError(f"invalid Engram shard: {name}")
        for _ in range(max(0, min(shape[0], total - row))):
            v = values(read_exact(source, 128 * DTYPES[dtype]), dtype)
            out.write(b"".join(q4(v[i:i + 32]) for i in range(0, 128, 32)).ljust(stride, b"\0"))
        row += shape[0]
    if row != align(total, 512):
        raise ValueError(f"Engram shard rows: expected {align(total, 512)}, got {row}")


def create_fixture(root):
    root.mkdir(parents=True, exist_ok=True)
    primes = [p for p in range(2, 54) if prime(p)]
    assert len(primes) == 16
    table = [(META[0], [16], primes), (META[1], [16], [0, *accumulate(primes[:-1])]),
             (META[2], [3], [17, 37, 61])]
    weights = {key: ("I64", shape, struct.pack(f"<{len(v)}q", *v)) for key, shape, v in table}

    def add(name, shape, phase=0):
        # Exactly BF16-representable values, varied across rows and shards.
        bf16 = (struct.unpack("<I", struct.pack("<f", ((i + phase) % 29 - 14) / 16))[0] >> 16
                for i in range(math.prod(shape)))
        weights[name] = "BF16", shape, struct.pack(f"<{math.prod(shape)}H", *bf16)

    add("lm_head.weight", [19, 35])
    add("model.language_model.embed_tokens.weight", [19, 35])
    add("model.language_model.layers.0.mlp.experts.gate_up_proj", [2, 37, 35])
    add("model.language_model.layers.0.mlp.experts.down_proj", [2, 35, 33])
    add("model.language_model.layers.0.linear_attn.A_log", [4])
    for i, name in enumerate(SHARDS):
        add(name, [4, 128], i)
    shard = "fixture.safetensors"
    obj, offset = {}, 0
    for key, (dtype, shape, data) in weights.items():
        obj[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    with (root / shard).open("xb") as f:
        header = json.dumps(obj, separators=(",", ":")).encode()
        header = header.ljust(align(len(header), 8), b" ")
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.writelines(data for _, _, data in weights.values())
    with (root / INDEX).open("x") as f:
        json.dump({"weight_map": {key: shard for key in weights}}, f, indent=2)
    with (root / "config.json").open("x") as f:
        json.dump({"text_config": {"norm_topk_prob": True}}, f)


def convert(args):
    root = args.source
    policy = args.norm_topk_prob
    if policy is None and (root / "config.json").is_file():
        with (root / "config.json").open("rb") as f:
            conf = json.load(f, object_pairs_hook=unique_object)
        setting = conf.get("text_config", conf).get("norm_topk_prob")
        if type(setting) is bool:
            policy = "true" if setting else "false"
    if policy is None:
        raise ValueError("resolve the matching HF norm_topk_prob policy and pass --norm-topk-prob true|false")
    paths = (args.weights.resolve(), args.engram.resolve())
    if paths[0] == paths[1] or any(p.exists() for p in paths):
        raise ValueError("output paths must be distinct and must not exist")
    ckpt = Checkpoint(root, args.index or root / INDEX)
    with ExitStack() as stack:
        stack.callback(ckpt.close)
        temp = []
        for path in paths:
            f = stack.enter_context(NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False))
            stack.callback(Path(f.name).unlink, missing_ok=True)
            temp.append(f)
        pack_weights(temp[0], ckpt, policy == "true", args.expert_format)
        pack_engram(temp[1], ckpt, args.legacy_engram_pages)
        for f in temp:
            f.flush()
        os.link(temp[0].name, paths[0])
        try:
            os.link(temp[1].name, paths[1])
        except BaseException:
            paths[0].unlink()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="directory containing the indexed safetensors")
    parser.add_argument("--index", type=Path, help=f"override source/{INDEX}")
    parser.add_argument("--weights", type=Path, help="output .q4m5 file")
    parser.add_argument("--engram", type=Path, help="output .engram file")
    parser.add_argument("--legacy-engram-pages", action="store_true",
                        help="pad each Engram row to 4 KiB for older readers (default: compact 72-byte rows)")
    parser.add_argument("--norm-topk-prob", choices=("true", "false"), help="explicit HF router policy")
    parser.add_argument("--expert-format", choices=("q4-block32", "int4-tile"), default="q4-block32")
    parser.add_argument("--create-test-fixture", type=Path, metavar="DIR")
    args = parser.parse_args()
    try:
        if args.create_test_fixture is not None:
            if args.source or args.index or args.weights or args.engram or args.norm_topk_prob or args.legacy_engram_pages:
                parser.error("--create-test-fixture cannot be combined with conversion arguments")
            create_fixture(args.create_test_fixture)
        else:
            if not (args.source and args.weights and args.engram):
                parser.error("conversion requires source, --weights and --engram")
            convert(args)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError, struct.error) as error:
        parser.exit(1, f"pack_qwen4: {error}\n")


if __name__ == "__main__":
    main()
