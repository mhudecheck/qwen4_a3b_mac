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

    def test_projection_clipping_uses_wire_metadata_per_group(self):
        import numpy as np
        from pack_kitani_qwen4 import quantize_projection

        rng = np.random.default_rng(42)
        values = rng.normal(size=(65, 2, 64)).astype("<f4")
        values[0, 0] = 3.25
        values[0, 1] = np.linspace(-1e-9, 1e-9, 64)
        bf16 = (values.view("<u4") >> 16).astype("<u2")
        source = (bf16.astype("<u4") << 16).view("<f4")

        def errors(mse):
            packed = quantize_projection(bf16.tobytes(), (65, 128), mse=mse)
            wire = np.frombuffer(packed, "u1").reshape(65, 72)
            nibbles = wire[:, :64]
            codes = np.stack((nibbles & 15, nibbles >> 4), axis=-1).reshape(65, 2, 64)
            params = wire[:, 64:].view("<f2").reshape(65, 2, 2)
            decoded = codes.astype("<f4") * params[..., :1] + params[..., 1:]
            return np.square(decoded - source, dtype=np.float64).sum(axis=-1)

        baseline, clipped = errors(False), errors(True)
        self.assertTrue(np.all(clipped <= baseline))
        self.assertLess(clipped.sum(), baseline.sum())
        self.assertEqual(clipped[0, 0], 0)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            quantize_projection(bytes.fromhex("807f") * 64, (1, 64), mse=True)

    def test_wrong_base_cannot_publish_checkpoint(self):
        from pack_kitani_qwen4 import pack

        with tempfile.TemporaryDirectory() as tmp:
            base, output = Path(tmp) / "base", Path(tmp) / "out"
            base.write_bytes(b"other model")
            with self.assertRaisesRegex(ValueError, "reference hybrid"):
                pack(base, output, None)
            self.assertFalse(output.exists())
            self.assertEqual(base.read_bytes(), b"other model")
