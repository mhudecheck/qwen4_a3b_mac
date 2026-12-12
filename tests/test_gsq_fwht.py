import struct
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from tools import gsq_fwht_quant as lab


@unittest.skipUnless(np is not None, "numpy not installed")
class TestFWHT(unittest.TestCase):
    def test_involution_and_norm(self):
        x = np.random.default_rng(1).normal(size=(2, 5, 512)).astype(np.float32)
        original = x.copy()
        y = lab.fwht_512_normalized(x)
        np.testing.assert_array_equal(x, original)
        self.assertLess(np.max(abs(lab.fwht_512_normalized(y) - x)), 1e-5)
        np.testing.assert_allclose(np.linalg.norm(y, axis=-1),
                                   np.linalg.norm(x, axis=-1), rtol=1e-6)
        with self.assertRaises(ValueError):
            lab.fwht_512_normalized(x[..., :256])

    def test_spike(self):
        x = np.zeros(512)
        x[301] = 1
        y = lab.fwht_512_normalized(x)
        np.testing.assert_allclose(abs(y), 1 / np.sqrt(512))
        expected = [(-1) ** ((301 & i).bit_count()) for i in range(512)]
        np.testing.assert_allclose(y, np.array(expected) / np.sqrt(512))


@unittest.skipUnless(np is not None, "numpy not installed")
class TestWire(unittest.TestCase):
    def test_affine_layouts(self):
        rng = np.random.default_rng(5)
        for bits, size, pack, unpack in (
            (2, 20, lab.pack_q2_g64, lab.unpack_q2_g64),
            (3, 28, lab.pack_q3_g64, lab.unpack_q3_g64),
        ):
            with self.subTest(bits=bits):
                s = rng.random((3, 4)).astype(np.float16)
                b = rng.normal(size=(3, 4)).astype(np.float16)
                q = rng.integers(1 << bits, size=(3, 256), dtype=np.uint8)
                w = q * s.astype(np.float32).repeat(64, axis=1) + b.repeat(64, axis=1)
                buf = pack(w, s, b, q)
                self.assertEqual(len(buf), size * 12)
                # Independent little-endian reference including Q3 word crossings.
                ref = bytearray()
                for row in range(3):
                    tail = bytearray()
                    for g, group in enumerate(q[row].reshape(4, 64)):
                        pair = struct.pack('<ee', s[row, g], b[row, g])
                        if bits == 3:
                            ref.extend(pair)
                        else:
                            tail.extend(pair)
                        for half in group.reshape(2, 32):
                            word = sum(int(c) << (bits * i) for i, c in enumerate(half))
                            ref.extend(word.to_bytes(4 * bits, 'little'))
                    ref.extend(tail)
                self.assertEqual(buf, bytes(ref))
                for actual, expected in zip(unpack(buf, 3, 256), (w, s, b, q)):
                    self.assertEqual(actual.dtype, expected.dtype)
                    np.testing.assert_array_equal(actual, expected)


@unittest.skipUnless(np is not None, "numpy not installed")
class TestQuantization(unittest.TestCase):
    def test_half_tie_rounds_away_from_zero(self):
        w = np.zeros((1, 64))
        w[0, :2] = [2.5, 3.0]  # Q2 range [0, 3] gives unit scale.
        self.assertEqual(lab.quantize_rtn(w, 2).codes[0, 0], 3)

    def test_nonfinite_weights(self):
        w = np.zeros((1, 64))
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                w[0, 0] = value
                with self.assertRaisesRegex(ValueError, 'expected finite weights'):
                    lab.quantize_rtn(w, 2)

    def test_zero_scale_and_inactive_groups(self):
        w = np.repeat([[0., -2., 1.5]], 64, axis=1)
        for bits in (2, 3):
            with np.errstate(all='raise'):
                for result in (lab.quantize_rtn(w, bits), lab.quantize_mse_clipped(w, bits),
                               lab.quantize_gsq_hessian(w, np.zeros(192), bits)):
                    np.testing.assert_array_equal(result.weights, w)
                    self.assertTrue(np.all(result.scales == 0))

    def test_weighted_descent(self):
        rng = np.random.default_rng(19)
        w = rng.normal(size=(8, 128))
        h = rng.lognormal(sigma=2, size=128)
        for bits in (2, 3):
            initial = lab.quantize_gsq_hessian(w, h, bits, iters=0)
            fitted = lab.quantize_gsq_hessian(w, h, bits)
            clipped = lab.quantize_mse_clipped(w, bits)
            self.assertLess(np.sum(h * (w - fitted.weights) ** 2),
                            np.sum(h * (w - initial.weights) ** 2))
            self.assertLess(np.sum(h * (w - fitted.weights) ** 2),
                            np.sum(h * (w - clipped.weights) ** 2))

    def test_swiglu_output_error(self):
        x, w = lab.swiglu_fixture(seed=23)
        centered = x[:, :8] - x[:, :8].mean(0)
        kurtosis = (centered ** 4).mean(0) / (centered ** 2).mean(0) ** 2
        self.assertTrue(np.all(kurtosis > 30))
        target = x @ w.T
        for bits in (2, 3):
            with self.subTest(bits=bits):
                baseline = x @ lab.quantize_rtn(w, bits).weights.T
                fitted = lab.quantize_fwht_gsq(w, x, bits)
                output = lab.fwht_512_normalized(x) @ fitted.weights.T
                self.assertLess(np.mean((output - target) ** 2),
                                np.mean((baseline - target) ** 2))


if __name__ == '__main__':
    unittest.main()
