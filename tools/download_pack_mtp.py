#!/usr/bin/env python3
"""Download Qwen4-35B-A3B BF16 MTP tensors via HTTP Range requests and pack to .q4m5.

Pure Python 3 stdlib implementation:
  1. Reads reference/model.safetensors.index.json to locate all 31 mtp.* tensors.
  2. Fetches ONLY the safetensors JSON headers + exact byte ranges of the 31 mtp.*
     tensors from Hugging Face using parallel chunked HTTP Range requests with
     retries and resumable state tracking.
  3. Writes a clean local safetensors file (models/qwen4_mtp_bf16/mtp_bf16.safetensors)
     and verifies exact byte lengths and BF16 finiteness across all 31 tensors.
  4. Invokes ./build/pack_mtp_qwen4 to produce models/qwen4_a3b_4bit_mtp.q4m5 and
     validates the resulting .q4m5 header and tensor directory.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8}
Q4M5_HEADER = struct.Struct("<8sIIIIQQQI3I")
Q4M5_ENTRY = struct.Struct("<160s6QQQII3Q")
assert Q4M5_HEADER.size == 64 and Q4M5_ENTRY.size == 256

DTYPE_FP16 = 1
DTYPE_Q4_G64 = 7
DTYPE_Q4_G128 = 8
Q4M5_FLAG_NORM_TOPK_PROB = 1 << 0
Q4M5_FLAG_INTERLEAVED_GATE_UP = 1 << 1
VM_ALIGNMENT = 16 * 1024


class _SafeAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when redirected to a different host (e.g. CDN/CAS)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = urllib.parse.urlsplit(req.full_url).netloc.lower()
        new_host = urllib.parse.urlsplit(newurl).netloc.lower()
        if old_host != new_host:
            new_req.remove_header("Authorization")
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


def _build_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_SafeAuthRedirectHandler())


def _hf_token() -> str | None:
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        tok = os.environ.get(var, "").strip()
        if tok:
            return tok
    return None


def _align(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def check_bf16_finite(buf: bytes | memoryview, context: str) -> None:
    """Exact O(N) C-speed BF16 finiteness check using pure stdlib.

    In little-endian BF16 (u16 = (hi << 8) | lo), exponent bits 14..7 are all 1s
    (Inf or NaN) iff (u16 & 0x7F80) == 0x7F80, i.e. hi in {0x7F, 0xFF} AND lo >= 0x80.
    """
    if len(buf) % 2 != 0:
        raise ValueError(f"{context}: odd BF16 byte count ({len(buf)})")
    raw = buf if isinstance(buf, bytes) else bytes(buf)
    hi = raw[1::2]
    for marker in (0x7F, 0xFF):
        pos = hi.find(marker)
        while pos != -1:
            lo = raw[2 * pos]
            if lo >= 0x80:
                bits = (marker << 8) | lo
                raise ValueError(
                    f"{context}: non-finite BF16 value 0x{bits:04x} at element index {pos}"
                )
            pos = hi.find(marker, pos + 1)


def _fetch_range(
    opener: urllib.request.OpenerDirector,
    url: str,
    start: int,
    end_inclusive: int,
    token: str | None,
    timeout: float = 60.0,
    max_retries: int = 7,
) -> bytes:
    expected = end_inclusive - start + 1
    if start < 0 or expected <= 0:
        raise ValueError(f"invalid range {start}-{end_inclusive}")

    last_err: Exception | None = None
    for attempt in range(max_retries):
        headers = {
            "Range": f"bytes={start}-{end_inclusive}",
            "User-Agent": "qwen4-m5-mtp-downloader/1.0",
            "Accept-Encoding": "identity",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with opener.open(req, timeout=timeout) as resp:
                status = getattr(resp, "status", resp.getcode())
                content_range = resp.headers.get("Content-Range")
                if status != 206:
                    raise IOError(f"unexpected HTTP status {status} for Range {start}-{end_inclusive}")
                match = re.fullmatch(r"bytes ([0-9]+)-([0-9]+)/([0-9]+|\*)", content_range or "", re.I)
                if (not match or int(match[1]) != start or int(match[2]) != end_inclusive
                        or (match[3] != "*" and int(match[3]) <= end_inclusive)):
                    raise IOError(f"invalid Content-Range {content_range!r} for {start}-{end_inclusive}")

                chunks: list[bytes] = []
                got = 0
                while got < expected:
                    piece = resp.read(min(1024 * 1024, expected - got))
                    if not piece:
                        break
                    chunks.append(piece)
                    got += len(piece)
                data = b"".join(chunks) if len(chunks) != 1 else chunks[0]
                if len(data) != expected or resp.read(1):
                    raise IOError(
                        f"incorrect HTTP body length (expected {expected} bytes) "
                        f"for {start}-{end_inclusive}"
                    )
                return data
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
        ) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 404):
                raise
            if attempt + 1 < max_retries:
                delay = min(30.0, (1.5 ** attempt) + random.uniform(0.1, 0.7))
                time.sleep(delay)

    raise RuntimeError(
        f"failed to fetch range bytes={start}-{end_inclusive} from {url} "
        f"after {max_retries} attempts: {last_err}"
    )


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    view = memoryview(data)
    written = 0
    total = len(data)
    while written < total:
        n = os.pwrite(fd, view[written:], offset + written)
        if n <= 0:
            raise OSError(f"short pwrite at offset {offset + written}")
        written += n


def load_mtp_index(index_path: Path) -> dict[str, str]:
    with index_path.open("rb") as f:
        data = json.load(f)
    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError(f"{index_path}: missing weight_map")
    mtp_map = {k: v for k, v in weight_map.items() if k.startswith("mtp.")}
    if len(mtp_map) != 31:
        raise ValueError(f"{index_path}: expected 31 mtp.* tensors, found {len(mtp_map)}")
    return dict(sorted(mtp_map.items()))


def verify_local_safetensors(path: Path, expected_keys: set[str], verify_finite: bool = True,
                             expected_header: bytes | None = None) -> dict[str, dict]:
    """Validate safetensors framing, tensor byte sizes, disjointness, and BF16 finiteness."""
    size = path.stat().st_size
    if size < 10:
        raise ValueError(f"{path}: file too small ({size} bytes)")
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        if not 2 <= hdr_len <= 100_000_000 or 8 + hdr_len > size:
            raise ValueError(f"{path}: invalid safetensors header length {hdr_len}")
        raw_header = f.read(hdr_len)
        if expected_header is not None and raw_header != expected_header:
            raise ValueError(f"{path}: source or tensor header does not match the requested download")
        hdr = json.loads(raw_header)
        if not isinstance(hdr, dict):
            raise ValueError(f"{path}: invalid JSON header")
        data_base = 8 + hdr_len
        data_size = size - data_base

        tensors: dict[str, dict] = {}
        spans: list[tuple[int, int, str]] = []
        for k, rec in hdr.items():
            if k == "__metadata__":
                continue
            dtype = rec["dtype"]
            shape = rec["shape"]
            start, end = rec["data_offsets"]
            if dtype != "BF16":
                raise ValueError(f"{path}: expected BF16, got {dtype} for {k}")
            if not isinstance(shape, list) or any(type(d) is not int or d <= 0 for d in shape):
                raise ValueError(f"{path}: invalid tensor shape for {k}")
            expected_bytes = math.prod(shape) * DTYPE_BYTES[dtype]
            if end - start != expected_bytes:
                raise ValueError(
                    f"{path}: {k} byte length {end - start} != shape*dtype {expected_bytes}"
                )
            if not 0 <= start < end <= data_size:
                raise ValueError(f"{path}: {k} offsets [{start}, {end}) outside data ({data_size})")
            tensors[k] = rec
            spans.append((start, end, k))

        if set(tensors.keys()) != expected_keys:
            missing = sorted(expected_keys - set(tensors.keys()))
            extra = sorted(set(tensors.keys()) - expected_keys)
            raise ValueError(f"{path}: tensor set mismatch (missing={missing}, extra={extra})")

        cursor = 0
        for start, end, k in sorted(spans):
            if start != cursor:
                raise ValueError(f"{path}: gap or overlap before {k} ({start} != {cursor})")
            cursor = end
        if cursor != data_size:
            raise ValueError(f"{path}: trailing bytes ({cursor} != {data_size})")

        if verify_finite:
            buf_size = 16 * 1024 * 1024
            for start, end, k in sorted(spans):
                f.seek(data_base + start)
                remaining = end - start
                while remaining > 0:
                    n = min(remaining, buf_size)
                    chunk = f.read(n)
                    if len(chunk) != n:
                        raise IOError(f"{path}: short read verifying {k}")
                    check_bf16_finite(chunk, k)
                    remaining -= n
        return tensors


def download_mtp_safetensors(
    mtp_map: dict[str, str],
    repo: str,
    revision: str,
    out_path: Path,
    workers: int,
    chunk_mb: int,
    force: bool,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock inode stable across atomic renames of the data and state files.
    with Path(str(out_path) + ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _download_locked(mtp_map, repo, revision, out_path, workers, chunk_mb, force)


def _download_locked(mtp_map: dict[str, str], repo: str, revision: str, out_path: Path,
                     workers: int, chunk_mb: int, force: bool) -> None:
    expected_keys = set(mtp_map)

    token = _hf_token()
    opener = _build_opener()
    shards = sorted(set(mtp_map.values()))
    commit = revision
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        ref = urllib.parse.quote(revision, safe="")
        request = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/revision/{ref}")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        with opener.open(request, timeout=60) as response:
            commit = json.load(response).get("sha")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError(f"{repo}: could not resolve revision {revision!r} to an immutable commit")
    base_url = f"https://huggingface.co/{repo}/resolve/{commit}"

    print(f"[download] Fetching safetensors headers for {len(shards)} shard(s) from {repo} ...", flush=True)
    shard_headers: dict[str, tuple[int, dict]] = {}
    header_hashes = {}
    for shard in shards:
        url = f"{base_url}/{shard}"
        len_bytes = _fetch_range(opener, url, 0, 7, token)
        hdr_len = struct.unpack("<Q", len_bytes)[0]
        if not 2 <= hdr_len <= 100_000_000:
            raise ValueError(f"{shard}: invalid remote header length {hdr_len}")
        hdr_raw = _fetch_range(opener, url, 8, 8 + hdr_len - 1, token)
        hdr = json.loads(hdr_raw)
        header_hashes[shard] = hashlib.sha256(hdr_raw).hexdigest()
        shard_headers[shard] = (8 + hdr_len, hdr)
        print(f"  {shard}: header={hdr_len:,} B", flush=True)

    # Plan deterministic output safetensors layout.
    out_header_obj: dict[str, object] = {
        "__metadata__": {
            "format": "pt",
            "source_repo": repo,
            "source_revision": revision,
            "source_commit": commit,
            "source_headers": json.dumps(header_hashes, sort_keys=True),
            "source_index_sha256": hashlib.sha256(
                json.dumps(mtp_map, sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "subset": "mtp",
        }
    }
    plan_tensors: list[dict] = []
    out_cursor = 0
    for name in sorted(mtp_map.keys()):
        shard = mtp_map[name]
        remote_data_base, hdr = shard_headers[shard]
        if name not in hdr:
            raise ValueError(f"{shard}: missing tensor {name} in remote safetensors header")
        rec = hdr[name]
        dtype = rec["dtype"]
        shape = rec["shape"]
        r_start, r_end = rec["data_offsets"]
        if dtype != "BF16":
            raise ValueError(f"{name}: expected BF16, got {dtype}")
        if not isinstance(shape, list) or any(type(d) is not int or d <= 0 for d in shape):
            raise ValueError(f"{name}: invalid tensor shape")
        if type(r_start) is not int or type(r_end) is not int or not 0 <= r_start < r_end:
            raise ValueError(f"{name}: invalid remote data offsets")
        expected_bytes = math.prod(shape) * DTYPE_BYTES[dtype]
        nbytes = r_end - r_start
        if nbytes != expected_bytes:
            raise ValueError(f"{name}: byte size {nbytes} != shape*2 ({expected_bytes})")
        out_header_obj[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [out_cursor, out_cursor + nbytes],
        }
        plan_tensors.append(
            {
                "name": name,
                "shard": shard,
                "url": f"{base_url}/{shard}",
                "dtype": dtype,
                "shape": shape,
                "remote_offset": remote_data_base + r_start,
                "out_rel_offset": out_cursor,
                "nbytes": nbytes,
            }
        )
        out_cursor += nbytes

    header_bytes = json.dumps(out_header_obj, separators=(",", ":")).encode("utf-8")
    pad = _align(len(header_bytes), 8) - len(header_bytes)
    header_bytes += b" " * pad
    out_data_base = 8 + len(header_bytes)
    total_file_bytes = out_data_base + out_cursor

    if not force and out_path.is_file():
        try:
            verify_local_safetensors(out_path, expected_keys, expected_header=header_bytes)
            print(f"[download] Verified existing {out_path}. Skipping payload download.", flush=True)
            return
        except (ValueError, OSError, KeyError, TypeError) as exc:
            print(f"[download] Existing file invalid ({exc}); re-downloading.", flush=True)

    chunk_bytes = chunk_mb * 1024 * 1024
    if chunk_bytes <= 0 or chunk_bytes % 2 != 0:
        raise ValueError("chunk-mb must be a positive integer")

    # Split into <= chunk_bytes ranges (always even-aligned for BF16 finiteness verification).
    chunks: list[dict] = []
    for t in plan_tensors:
        pos = 0
        while pos < t["nbytes"]:
            n = min(chunk_bytes, t["nbytes"] - pos)
            chunks.append(
                {
                    "id": len(chunks),
                    "name": t["name"],
                    "url": t["url"],
                    "remote_start": t["remote_offset"] + pos,
                    "remote_end": t["remote_offset"] + pos + n - 1,
                    "out_offset": out_data_base + t["out_rel_offset"] + pos,
                    "nbytes": n,
                }
            )
            pos += n

    plan_digest = hashlib.sha256(
        json.dumps(
            {
                "header_sha256": hashlib.sha256(header_bytes).hexdigest(),
                "total_file_bytes": total_file_bytes,
                "chunk_bytes": chunk_bytes,
                "tensors": [
                    (t["name"], t["shard"], t["remote_offset"], t["nbytes"]) for t in plan_tensors
                ],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    part_path = Path(str(out_path) + ".part")
    state_path = Path(str(out_path) + ".state.json")

    completed: dict[int, str] = {}
    resuming = False
    if not force and part_path.is_file() and state_path.is_file():
        try:
            st = json.loads(state_path.read_text("utf-8"))
            if (
                isinstance(st, dict) and st.get("plan_digest") == plan_digest
                and part_path.stat().st_size == total_file_bytes
            ):
                with part_path.open("rb") as part:
                    resuming = part.read(out_data_base) == struct.pack("<Q", len(header_bytes)) + header_bytes
                    saved = st.get("completed", {})
                    if resuming and isinstance(saved, dict):
                        for chunk in chunks:
                            digest = saved.get(str(chunk["id"]))
                            if not isinstance(digest, str):
                                continue
                            part.seek(chunk["out_offset"])
                            data = part.read(chunk["nbytes"])
                            if len(data) == chunk["nbytes"] and hashlib.sha256(data).hexdigest() == digest:
                                completed[chunk["id"]] = digest
        except (OSError, ValueError):
            completed = {}
            resuming = False

    flags = os.O_RDWR | os.O_CREAT
    if not resuming:
        flags |= os.O_TRUNC
    fd = os.open(part_path, flags, 0o666)
    try:
        os.ftruncate(fd, total_file_bytes)
        _pwrite_all(fd, struct.pack("<Q", len(header_bytes)) + header_bytes, 0)

        already_bytes = sum(chunks[i]["nbytes"] for i in completed)
        pending = [c for c in chunks if c["id"] not in completed]
        print(
            f"[download] Target: {out_path} ({len(plan_tensors)} tensors, "
            f"{out_cursor / 1e6:.2f} MB payload, {len(chunks)} chunks @ {chunk_mb} MiB, "
            f"workers={workers})",
            flush=True,
        )
        if resuming and completed:
            print(
                f"[download] Resuming: {len(completed)}/{len(chunks)} chunks "
                f"({already_bytes / 1e6:.2f} MB) already completed.",
                flush=True,
            )

        state_lock = threading.Lock()
        done_bytes = already_bytes
        done_chunks = len(completed)
        last_save = time.monotonic()
        last_log = time.monotonic()
        t_start = time.monotonic()

        def save_state() -> None:
            tmp_state = Path(str(state_path) + ".tmp")
            payload = {
                "plan_digest": plan_digest,
                "completed": completed,
                "total_chunks": len(chunks),
            }
            tmp_state.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp_state, state_path)

        # Each worker thread gets its own OpenerDirector for clean concurrency.
        tls = threading.local()

        def worker(chunk: dict) -> tuple[int, int, str]:
            op = getattr(tls, "opener", None)
            if op is None:
                op = _build_opener()
                tls.opener = op
            data = _fetch_range(op, chunk["url"], chunk["remote_start"], chunk["remote_end"], token)
            check_bf16_finite(data, f"{chunk['name']} (chunk {chunk['id']})")
            _pwrite_all(fd, data, chunk["out_offset"])
            return chunk["id"], chunk["nbytes"], hashlib.sha256(data).hexdigest()

        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(worker, c) for c in pending]
                for fut in as_completed(futures):
                    cid, nbytes, digest = fut.result()
                    now = time.monotonic()
                    with state_lock:
                        completed[cid] = digest
                        done_chunks += 1
                        done_bytes += nbytes
                        if now - last_save >= 2.0:
                            save_state()
                            last_save = now
                        if now - last_log >= 2.0 or done_chunks == len(chunks):
                            elapsed = max(1e-3, now - t_start)
                            rate = (done_bytes - already_bytes) / elapsed / 1e6
                            pct = 100.0 * done_bytes / out_cursor
                            print(
                                f"  [{done_chunks:3d}/{len(chunks)}] "
                                f"{done_bytes / 1e6:7.2f} / {out_cursor / 1e6:.2f} MB "
                                f"({pct:5.1f}%) @ {rate:5.1f} MB/s",
                                flush=True,
                            )
                            last_log = now
        finally:
            with state_lock:
                if completed and len(completed) < len(chunks):
                    save_state()

        os.fsync(fd)
    finally:
        os.close(fd)

    if len(completed) != len(chunks):
        raise RuntimeError(f"incomplete download: {len(completed)}/{len(chunks)} chunks")

    print(f"[verify] Performing full-file byte-length and BF16 finiteness audit on {part_path} ...", flush=True)
    verify_local_safetensors(part_path, expected_keys, expected_header=header_bytes)
    os.replace(part_path, out_path)
    if state_path.exists():
        state_path.unlink()
    print(f"[download] Saved and verified {out_path} ({total_file_bytes:,} bytes).", flush=True)


def verify_q4m5(path: Path, expected_keys: set[str]) -> None:
    size = path.stat().st_size
    with path.open("rb") as f:
        hdr_raw = f.read(Q4M5_HEADER.size)
        if len(hdr_raw) != Q4M5_HEADER.size:
            raise ValueError(f"{path}: truncated Q4M5 header")
        (
            magic,
            version,
            header_bytes,
            tensor_count,
            dir_entry_bytes,
            dir_offset,
            data_offset,
            file_bytes,
            flags,
            r0,
            r1,
            r2,
        ) = Q4M5_HEADER.unpack(hdr_raw)
        if magic != b"Q4M5\0\0\0\0" or version != 1 or header_bytes != 64 or dir_entry_bytes != 256:
            raise ValueError(f"{path}: invalid Q4M5 header fields")
        if tensor_count != len(expected_keys) or file_bytes != size:
            raise ValueError(
                f"{path}: tensor_count={tensor_count} (expected {len(expected_keys)}), "
                f"file_bytes={file_bytes} (actual {size})"
            )
        directory_end = dir_offset + tensor_count * dir_entry_bytes
        if (dir_offset != header_bytes or not directory_end <= data_offset <= size
                or data_offset % VM_ALIGNMENT != 0 or (r0, r1, r2) != (0, 0, 0)):
            raise ValueError(f"{path}: invalid Q4M5 offsets or reserved fields")
        expected_flags = Q4M5_FLAG_NORM_TOPK_PROB | Q4M5_FLAG_INTERLEAVED_GATE_UP
        if flags != expected_flags:
            raise ValueError(f"{path}: unexpected flags 0x{flags:x} (expected 0x{expected_flags:x})")

        f.seek(dir_offset)
        seen: set[str] = set()
        spans: list[tuple[int, int]] = []
        counts = {DTYPE_FP16: 0, DTYPE_Q4_G64: 0, DTYPE_Q4_G128: 0}
        for _ in range(tensor_count):
            rec = Q4M5_ENTRY.unpack(f.read(Q4M5_ENTRY.size))
            name_raw = rec[0]
            nul = name_raw.find(0)
            if nul <= 0 or any(b != 0 for b in name_raw[nul:]):
                raise ValueError(f"{path}: invalid NUL padding in directory entry name")
            name = name_raw[:nul].decode("utf-8")
            shape = list(rec[1:7])
            offset, byte_size, dtype, rank = rec[7], rec[8], rec[9], rec[10]
            if (not 1 <= rank <= 6 or any(d == 0 for d in shape[:rank])
                    or any(d != 0 for d in shape[rank:]) or rec[11:14] != (0, 0, 0)):
                raise ValueError(f"{path}: invalid directory entry metadata for {name}")
            if offset < data_offset or offset % VM_ALIGNMENT != 0 or offset + byte_size > size:
                raise ValueError(f"{path}: invalid offset/size for {name}")
            dims = shape[:rank]
            vals = math.prod(dims)
            k = dims[-1]
            if dtype == DTYPE_FP16:
                exp_bytes = vals * 2
            elif dtype == DTYPE_Q4_G64:
                if k % 64 != 0:
                    raise ValueError(f"{path}: {name} Q4_G64 k={k} not multiple of 64")
                exp_bytes = (vals // k) * ((k // 64) * 36)
            elif dtype == DTYPE_Q4_G128:
                if k % 128 != 0:
                    raise ValueError(f"{path}: {name} Q4_G128 k={k} not multiple of 128")
                exp_bytes = (vals // k) * ((k // 128) * 68)
            else:
                raise ValueError(f"{path}: unexpected dtype {dtype} for {name}")
            if byte_size != exp_bytes:
                raise ValueError(f"{path}: {name} byte_size={byte_size} != expected {exp_bytes}")
            if name in seen:
                raise ValueError(f"{path}: duplicate tensor {name}")
            seen.add(name)
            counts[dtype] += 1
            spans.append((offset, offset + byte_size))

        if seen != expected_keys:
            raise ValueError(f"{path}: tensor key set mismatch")
        spans.sort()
        last = data_offset
        for s, e in spans:
            if s < last:
                raise ValueError(f"{path}: overlapping tensor payloads")
            last = e

    print(
        f"[verify] Validated {path}: {size:,} bytes ({size / 1e6:.2f} MB), "
        f"{len(seen)} tensors (Q4_G128={counts[DTYPE_Q4_G128]}, "
        f"Q4_G64={counts[DTYPE_Q4_G64]}, FP16={counts[DTYPE_FP16]}), "
        f"flags=0x{flags:x}, 16 KiB aligned.",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index",
        type=Path,
        default=Path("reference/model.safetensors.index.json"),
        help="Path to HF model.safetensors.index.json",
    )
    parser.add_argument("--repo", default="Qwen/Qwen4-35B-A3B", help="Hugging Face repo ID")
    parser.add_argument("--revision", default="main", help="Hugging Face revision/branch")
    parser.add_argument(
        "--safetensors-out",
        type=Path,
        default=Path("models/qwen4_mtp_bf16/mtp_bf16.safetensors"),
        help="Output path for combined local BF16 MTP safetensors",
    )
    parser.add_argument(
        "--q4m5-out",
        type=Path,
        default=Path("models/qwen4_a3b_4bit_mtp.q4m5"),
        help="Output path for packed 4-bit MTP .q4m5 checkpoint",
    )
    parser.add_argument(
        "--packer",
        type=Path,
        default=Path("./build/pack_mtp_qwen4"),
        help="Path to compiled pack_mtp_qwen4 binary",
    )
    parser.add_argument("--workers", type=int, default=8, help="Parallel Range download workers (default: 8)")
    parser.add_argument("--chunk-mb", type=int, default=16, help="Range request chunk size in MiB (default: 16)")
    parser.add_argument("--skip-pack", action="store_true", help="Only download/verify safetensors, do not pack")
    parser.add_argument("--force", action="store_true", help="Re-download even if valid safetensors already exists")
    args = parser.parse_args()

    mtp_map = load_mtp_index(args.index)
    download_mtp_safetensors(
        mtp_map=mtp_map,
        repo=args.repo,
        revision=args.revision,
        out_path=args.safetensors_out,
        workers=max(1, args.workers),
        chunk_mb=args.chunk_mb,
        force=args.force,
    )

    if args.skip_pack:
        return 0

    if not args.packer.is_file():
        raise FileNotFoundError(
            f"packer binary not found at {args.packer}; build it first with: make build/pack_mtp_qwen4"
        )

    cmd = [str(args.packer), str(args.safetensors_out), str(args.q4m5_out)]
    print(f"[pack] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    verify_q4m5(args.q4m5_out, set(mtp_map.keys()))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted; partial download state saved for resume.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"download_pack_mtp.py: error: {exc}", file=sys.stderr)
        raise SystemExit(1)
