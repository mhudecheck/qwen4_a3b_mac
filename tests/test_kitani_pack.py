import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "optional Kitani packer requires NumPy")
class KitaniPackTests(unittest.TestCase):
    def test_two_groups_with_distinct_affine_parameters(self):
        import numpy as np
        from pack_kitani_qwen4 import quantize_projection

        first = np.tile(np.arange(16) - 5, 4)
        second = np.full(64, 3.25)
        weights = np.concatenate((first, second)).astype("<f4")
        raw = (weights.view("<u4") >> 16).astype("<u2").tobytes()
        packed = quantize_projection(raw, (1, 128))
        self.assertEqual(packed[:32], bytes(range(0x10, 0x100, 0x22)) * 4)
        self.assertEqual(packed[32:64], bytes(32))
        np.testing.assert_array_equal(np.frombuffer(packed[64:], dtype="<f2"), [1, -5, 0, 3.25])

    def test_wrong_base_cannot_publish_checkpoint(self):
        from pack_kitani_qwen4 import pack

        with tempfile.TemporaryDirectory() as tmp:
            base, output = Path(tmp) / "base", Path(tmp) / "out"
            base.write_bytes(b"other model")
            with self.assertRaisesRegex(ValueError, "reference hybrid"):
                pack(base, output, None)
            self.assertFalse(output.exists())
            self.assertEqual(base.read_bytes(), b"other model")
