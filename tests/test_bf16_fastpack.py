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
