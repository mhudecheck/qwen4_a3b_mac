"""Exercise the training-only collector and its binary stream with synthetic CPU inputs."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None
else:
    from tools.precision import calibrate


@unittest.skipUnless(np is not None and shutil.which("clang++"), "requires NumPy and clang++")
class Calibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.root = Path(work.name)
        (cls.root / "build").mkdir()
        sdk = []
        if sys.platform == "darwin":
            path = subprocess.check_output(["make", "-s", "print-sdkroot"], cwd=calibrate.ROOT, text=True).strip()
            sdk = ["-isysroot", path]
        subprocess.run(["clang++", *sdk, "-std=c++20", "-O2", "-Iinclude", "-Itools", "tests/calibration_stub.cpp",
                        "-o", cls.root / "build/collect_hessian"], cwd=calibrate.ROOT, check=True)
        (cls.root / "manifest.json").write_text(json.dumps([{"split": s} for s in ("train", "validation", "train")]))
        for index, length in ((0, 24), (2, 29)):  # No files exist for the validation prompt.
            (cls.root / f"{index}.ids").write_text("1 " * length)
            (cls.root / f"{index}.bin").touch()

    def capture(self, layer, output, mode="ok"):
        with patch.object(calibrate, "ROOT", self.root), contextlib.redirect_stdout(io.StringIO()):
            calibrate.capture(self.root / mode, self.root / (mode + "-calls"), self.root, output, layer)

    def test_every_layer_with_one_prefill_per_prefix(self):
        output = self.root / "all"
        self.capture(None, output)
        self.assertEqual((self.root / "ok-calls").read_text().split(), ["24", "29"])
        self.assertEqual(len(list(output.iterdir())), 40)
        for layer in range(40):
            with np.load(output / f"{layer}.npz") as record:
                counts = np.zeros(256, dtype="<u8")
                counts[layer:layer + 8] = 53
                np.testing.assert_array_equal(record["counts"], counts)
                np.testing.assert_array_equal(record["gate"][:, 0], counts * (layer + 1)**2)
                np.testing.assert_array_equal(record["down"][:, -1], counts * (layer + .5)**2)
        self.capture(17, self.root / "one")
        with np.load(output / "17.npz") as a, np.load(self.root / "one/17.npz") as b:
            for key in ("gate", "down", "counts"):
                np.testing.assert_array_equal(a[key], b[key])
        with self.assertRaises(FileExistsError):
            self.capture(None, output)

    def test_failed_capture_never_publishes(self):
        output = self.root / "failed"
        for mode in ("missing", "bad-offsets", "nan"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.capture(3, output, mode)
            self.assertEqual(list(output.iterdir()), [])
