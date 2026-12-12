"""Tiny Q4M5 fixtures for transferring the fitted projections between layouts."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.precision import kitani


class ProjectionOverlay(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.kitani, self.packed, self.output = (root / name for name in ("original", "packed", "result"))
        (root / "kitani_projections.json").write_text(json.dumps([{"name": "fit", "shape": [1, 128]}]))
        self.enterContext(patch.object(kitani, "TOOLS", root))
        self.fixture(self.kitani, 3, b"K")

    @staticmethod
    def fixture(path, flags, tag, dense=b"D", offset=1280, version=1):
        def record(name, address):
            return kitani.ENTRY.pack(name, 1, 128, 0, 0, 0, 0, address, 72, 7, 2, 0, 0, 0)

        blob = bytearray(1792)
        blob[:64] = kitani.HEADER.pack(b"Q4M5", version, 64, 3, 256, 64, 1024, len(blob), flags, 0, 0, 0)
        blob[64:832] = (record(b"fit", 1024) + record(b"layer.mlp.experts.down_proj", offset)
                        + record(b"dense", 1536))
        blob[1024:1096] = blob[1280:1352] = tag * 72
        blob[1536:1608] = dense * 72
        path.write_bytes(blob)

    def test_only_fitted_projection_changes(self):
        self.fixture(self.packed, 7, b"P")
        original = self.packed.read_bytes()
        kitani.overlay(self.kitani, self.packed, self.output)
        self.assertEqual(self.output.read_bytes(), original[:1024] + b"K" * 72 + original[1096:])
        self.assertEqual(self.packed.read_bytes(), original)
        with self.assertRaises(FileExistsError):
            kitani.overlay(self.kitani, self.packed, self.output)

    def test_mismatch_never_publishes_partial_file(self):
        for case in (dict(dense=b"X"), dict(flags=1), dict(offset=1024), dict(offset=1281), dict(version=2)):
            with self.subTest(case=case):
                self.fixture(self.packed, tag=b"P", **{"flags": 7, **case})
                with self.assertRaises(ValueError):
                    kitani.overlay(self.kitani, self.packed, self.output)
                self.assertFalse(self.output.exists())

    def test_truncated_checkpoint(self):
        self.fixture(self.packed, 3, b"P")
        self.packed.write_bytes(self.packed.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            kitani.overlay(self.kitani, self.packed, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
