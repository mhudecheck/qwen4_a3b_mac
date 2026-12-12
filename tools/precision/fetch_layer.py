"""Extract a single pair of routed BF16 tensors from the pinned Kitani shards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from download_pack_mtp import _build_opener, _fetch_range


REVISION = "850b985a8b6cdad6f2637dcffaa2f8d1dd6e8ce9"
BASE = f"https://huggingface.co/kitaniai/Qwen4-35B-A3B-Uncensored/resolve/{REVISION}"
CHUNK = 8 << 20


def fetch(part):
    shard, offset, size = part
    url = f"{BASE}/{shard}?offset={offset}&length={size}"
    return _fetch_range(_build_opener(), url, offset, offset + size - 1, None)


def extract(layer, output):
    if output.exists():
        raise FileExistsError(output)
    with _build_opener().open(f"{BASE}/model.safetensors.index.json", timeout=30) as f:
        index = json.load(f)["weight_map"]
    entries, parts, cursor = {}, [], 0
    for suffix, shape in (("gate_up_proj", [256, 1024, 2048]), ("down_proj", [256, 2048, 512])):
        key = f"model.language_model.layers.{layer}.mlp.experts.{suffix}"
        shard = index[key]
        length, = struct.unpack("<Q", fetch((shard, 0, 8)))
        if not 0 < length <= 64 << 20:
            raise ValueError("invalid safetensors header length")
        entry = json.loads(fetch((shard, 8, length)))[key]
        start, end = entry["data_offsets"]
        size = end - start
        if entry["dtype"] != "BF16" or entry["shape"] != shape or start < 0 or size != 2 * shape[0] * shape[1] * shape[2]:
            raise ValueError(f"unexpected BF16 layout for {key}: {entry}")
        print(key, shard, start + 8 + length, size, flush=True)
        entries[key] = dict(entry, data_offsets=[cursor, cursor + size])
        cursor += size
        for i in range(start, end, CHUNK):
            parts.append((shard, length + 8 + i, min(CHUNK, end - i)))
    header = json.dumps(entries, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    with tempfile.NamedTemporaryFile(dir=output.parent) as tmp:
        tmp.write(struct.pack("<Q", len(header)))
        tmp.write(header)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i in range(0, len(parts), 8):
                for data in pool.map(fetch, parts[i:i+8]):
                    tmp.write(data)
                print(tmp.tell(), "bytes", flush=True)
        tmp.flush()
        tmp.seek(0)
        print("SHA-256", hashlib.file_digest(tmp, "sha256").hexdigest())
        os.link(tmp.name, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layer", type=int, choices=range(40))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.layer, args.output)
