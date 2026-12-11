import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import download_pack_mtp as download


class Response(io.BytesIO):
    def __init__(self, body, status=206, content_range=None):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Range": content_range}

    def getcode(self):
        return self.status


class DownloaderTest(unittest.TestCase):
    def test_strict_range_and_body(self):
        def fetch(body=b"ab", status=206, header="bytes 0-1/4"):
            opener = Mock()
            opener.open.return_value = Response(body, status, header)
            return download._fetch_range(
                opener, "https://example.invalid/s", 0, 1, None, max_retries=1
            )

        self.assertEqual(fetch(), b"ab")
        for header in (
            None,
            "junk",
            "octets 0-1/4",
            "bytes 2-3/4",
            "bytes 0-1/1",
            "bytes 0-1/4 extra",
        ):
            with self.subTest(header=header), self.assertRaises(RuntimeError):
                fetch(header=header)
        for body in (b"a", b"abc"):
            with self.subTest(body=body), self.assertRaises(RuntimeError):
                fetch(body=body)
        with self.assertRaises(RuntimeError):
            fetch(status=200)

    def test_cached_tensor_must_be_bf16(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "test"
            header = json.dumps(
                {"x": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}
            ).encode()
            dest.write_bytes(struct.pack("<Q", len(header)) + header + bytes(2))
            with self.assertRaisesRegex(ValueError, "expected BF16"):
                download.verify_local_safetensors(dest, {"x"}, verify_finite=False)

    def test_q4m5_rejects_header_as_payload_and_empty_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "packed"
            for extent, data_offset, error in (
                (1, 0, "offsets"),
                (0, download.VM_ALIGNMENT, "entry metadata"),
            ):
                with self.subTest(extent=extent, data_offset=data_offset):
                    size = max(320, data_offset + 2 * extent)
                    header = download.Q4M5_HEADER.pack(
                        b"Q4M5", 1, 64, 1, 256, 64, data_offset, size, 3, 0, 0, 0
                    )
                    entry = download.Q4M5_ENTRY.pack(
                        b"x", extent, 0, 0, 0, 0, 0, data_offset, 2 * extent,
                        download.DTYPE_FP16, 1, 0, 0, 0,
                    )
                    path.write_bytes((header + entry).ljust(size, b"\0"))
                    with self.assertRaisesRegex(ValueError, error):
                        download.verify_q4m5(path, {"x"})

    def test_resume_identity_and_chunk_hashes(self):
        for change in (
            "none",
            "repo",
            "revision",
            "commit",
            "header",
            "corrupt",
            "manifest",
        ):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                self.check_resume(change, Path(tmp) / "weights")

    def check_resume(self, change, dest):
        names = {"mtp.a": "s", "mtp.b": "s"}
        repo, revision, commit = "one/repo", "main", "a" * 40
        header = {
            name: {"dtype": "BF16", "shape": [1], "data_offsets": [2 * i, 2 * i + 2]}
            for i, name in enumerate(names)
        }
        header["__metadata__"] = {"version": "1"}
        interrupts = True
        calls = []

        def request(_opener, url, start, end, _token):
            self.assertIn("/resolve/" + commit + "/", url)
            raw = json.dumps(header).encode()
            base = 8 + len(raw)
            if start >= base:
                calls.append(start - base)
                if interrupts and start == base + 2:
                    raise OSError("interrupted")
            return (struct.pack("<Q", len(raw)) + raw + b"\x01\x02\x03\x04")[
                start : end + 1
            ]

        opener = Mock()
        opener.open.side_effect = lambda *a, **kw: io.BytesIO(
            json.dumps({"sha": commit}).encode()
        )

        def run():
            with (
                patch.object(download, "_build_opener", return_value=opener),
                patch.object(download, "_hf_token", return_value=None),
                patch.object(download, "_fetch_range", side_effect=request),
                patch.object(
                    download, "as_completed", side_effect=lambda futures: futures
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                download.download_mtp_safetensors(
                    names, repo, revision, dest, 1, 1, False
                )

        with self.assertRaisesRegex(IOError, "interrupted"):
            run()
        self.assertFalse(dest.exists())
        if change == "repo":
            repo = "two/repo"
        elif change == "revision":
            revision = "next"
        elif change == "commit":
            commit = "b" * 40
        elif change == "header":
            header["__metadata__"]["version"] = "2"
        elif change == "corrupt":
            with Path(str(dest) + ".part").open("r+b") as part:
                part.seek(-4, 2)
                part.write(bytes(2))
        elif change == "manifest":
            state = Path(str(dest) + ".state.json")
            manifest = json.loads(state.read_text())
            manifest["completed"] = [0, 1]
            state.write_text(json.dumps(manifest))
        interrupts = False
        calls.clear()
        run()
        self.assertEqual(calls, [2] if change == "none" else [0, 2])
        self.assertEqual(dest.read_bytes()[-4:], b"\x01\x02\x03\x04")
        calls.clear()
        run()
        self.assertEqual(calls, [])
        revision = "other"
        run()
        self.assertEqual(calls, [0, 2])
