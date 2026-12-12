"""CPU regression checks for the accelerated direct Q3_G64 conversion."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from tools.precision import pack_bf16 as packer


def as_bf16(a):
    return np.ascontiguousarray((np.asarray(a, dtype="<f4").view("<u4") >> 16).astype("<u2"))


@unittest.skipUnless(np is not None and shutil.which("clang++"), "requires NumPy and clang++")
class FastPackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.fast = packer.kernel(cls.root)
        cls.scalar = packer.kernel(cls.root, scalar=True)

    def test_activation_weighting_respects_minmax_error(self):
        rng = np.random.default_rng(37)
        raw = as_bf16(rng.standard_normal((16, 512)) / 4)
        ref = (raw.astype("<u4") << 16).view("<f4").reshape(-1, 64)
        h = np.ones(512, dtype="<f4")
        h[::17] = 300

        def loss(reconstructed):
            diff = (ref - reconstructed).astype(np.float64)
            return ((diff * diff).reshape(-1, 512) * h).reshape(-1, 64).sum(1)

        def decode(diag):
            buf = packer.quantize(self.fast, raw, diag, 3, False).reshape(-1, 28)
            ab = buf[:, :4].view("<f2").astype(np.float32)
            bits = np.unpackbits(buf[:, 4:], axis=1, bitorder="little")
            q = bits.reshape(-1, 64, 3) @ np.array([1, 2, 4], dtype=np.float32)
            return q * ab[:, :1] + ab[:, 1:]

        bias = ref.min(1, keepdims=True)
        scale = ((ref.max(1, keepdims=True) - bias) / 7).astype("<f2").astype("<f4")
        codes = np.floor(np.clip((ref - bias) / scale, 0, 7) + .5)
        weighted = loss(decode(h))
        self.assertTrue(np.all(weighted <= loss(codes * scale + bias) + 1e-10))
        self.assertLess(weighted.sum(), loss(decode(np.ones_like(h))).sum())

    def test_invalid_width_and_diagonals(self):
        raw = as_bf16(np.ones((2, 128)))
        for bits in (2, 4):
            with self.assertRaises(ValueError):
                packer.quantize(self.fast, raw, np.ones(128), bits, False)
        for diag in (np.zeros(128), np.ones(64), np.full(128, -1.), np.full(128, np.inf)):
            with self.assertRaises(ValueError):
                packer.quantize(self.fast, raw, diag, 3, False)

    def test_missing_groups_use_only_observed_activations(self):
        path = self.root / "diagonals.npz"
        gate = np.zeros((2, 128), dtype="<f8")
        down = np.ones((2, 64), dtype="<f8")
        np.savez(path, gate=gate, down=down)
        with self.assertRaisesRegex(ValueError, "no calibration"):
            packer.hessians(path, 2, 128, 64, 3)
        gate[0] = np.arange(128) + 1
        np.savez(path, gate=gate, down=down)
        observed, _ = packer.hessians(path, 2, 128, 64, 3)
        np.testing.assert_array_equal(observed[0], observed[1])
        self.assertEqual(observed[1, 0], 1 / 64)
        self.assertEqual(observed[1, 64], 65 / 128)

    def test_scalar_wire_parity(self):
        rng = np.random.default_rng(42003)
        # Cover zero and subnormal half scales, large biases, repeated
        # values, and channels that have never been activated.
        weights = rng.standard_normal((128, 2048)) * 0.05
        weights[:4] = np.array([0.0, 1.0, -2.0**-28, 65280.0])[:, None]
        weights[4:8] *= 2.0**-21
        weights[8:12] = rng.choice([-65280., -1024., -1., 0., 32., 65280.], (4, 2048))
        weights[12:16] = np.resize(np.arange(-14., 15.) / 8, (4, 2048))
        raw = as_bf16(weights)
        h = 10.0**rng.uniform(-10, 0, size=2048)
        h[::5] = 0
        for src, diag, gate in ((raw, h, True), (raw[:, :512].copy(), np.ones(512), False)):
            reference = packer.quantize(self.scalar, src, diag, 3, gate)
            actual = packer.quantize(self.fast, src, diag, 3, gate)
            np.testing.assert_array_equal(actual, reference)

    def test_bounded_queue_preserves_order_and_interleave(self):
        rng = np.random.default_rng(9981)
        raw = as_bf16(rng.standard_normal((13, 10, 128)))
        diag = rng.random((13, 128))
        shard = self.root / "experts"
        header = bytes(range(32))
        shard.write_bytes(header + raw.tobytes())
        for jobs, gate in ((1, False), (3, True), (8, True)):
            with ThreadPoolExecutor(jobs) as pool:
                chunks = list(packer.quantized_experts(pool, jobs, self.fast, shard, len(header),
                                                       raw.shape, diag, 3, gate))
            expected = [packer.quantize(self.scalar, x, h, 3, gate) for x, h in zip(raw, diag)]
            np.testing.assert_array_equal(chunks, expected)

    def test_bad_expert_stops_stream(self):
        raw = np.zeros((9, 2, 64), dtype="<u2")
        raw[5, 0, 1] = 0x7f80
        shard = self.root / "invalid"
        shard.write_bytes(raw.tobytes())
        with ThreadPoolExecutor(2) as pool:
            stream = packer.quantized_experts(pool, 2, self.fast, shard, 0, raw.shape, np.ones((9, 64)), 3, False)
            for _ in range(5):
                next(stream)
            with self.assertRaisesRegex(ValueError, "invalid BF16"):
                next(stream)


if __name__ == "__main__":
    unittest.main()
