import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from tools.precision import audit_q3 as audit


@unittest.skipUnless(np is not None, "audit requires NumPy")
class AuditTests(unittest.TestCase):
    def test_little_endian_three_bit_groups(self):
        codes = [0, 7, 1, 6, 2, 5, 3, 4] * 8
        payload = sum(x << (3*i) for i, x in enumerate(codes)).to_bytes(24, "little")
        buf = np.array([0.25, -0.5], dtype="<f2").tobytes() + payload
        actual = audit.decode(np.frombuffer(buf, "u1").reshape(1, 1, 1, 28))
        np.testing.assert_equal(actual.ravel(), np.array(codes) * .25 - .5)

    def test_coverage_and_weighted_loss(self):
        expected = np.ones((2, 2, 8))
        decoded = expected.copy()
        decoded[0, 1, 1] += 2
        weights = np.zeros((2, 8))
        weights[0, 1] = 5
        mse, loss, cos = audit.measure(expected, decoded, weights)
        self.assertEqual((mse, loss), (.125, 20))
        self.assertLess(cos, 1)
        weights[0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            audit.measure(expected, decoded, weights)
