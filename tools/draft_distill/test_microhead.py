"""CPU checks for within-block history dependence and backpropagation."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from microhead import D, K, R, TOP, export, greedy, init, objective


class RecurrentSelectorTests(unittest.TestCase):
    def test_same_latest_token_different_prior_history(self):
        # Both paths first choose ID 2. The only difference on proposal 2 is
        # the recurrent state computed from the anchor one step earlier.
        pred = np.zeros((5, R), "f4")
        succ = np.zeros_like(pred)
        pred[0, 0], pred[1, 0] = 1, -1
        succ[3, 0], succ[4, 0] = 1, -1
        w = {k: np.zeros_like(x) for k, x in init(np.random.default_rng(0)).items()}
        for name in ("token", "recur", "output"):
            w[name][0, 0] = 1
        query = np.zeros((2, K, R), "f4")
        ids = np.full((2, K, TOP), 2)
        ids[:, 1, :2] = [3, 4]
        unary = np.full((2, K, TOP), -100, "f4")
        unary[:, :, 0] = 0
        unary[:, 1, 1] = 0

        def replay():
            return greedy(w, pred, succ, np.array([0, 1]), query, ids, unary, np.array([K, K]))[0]

        expected = replay()
        self.assertEqual(expected[:, :2].tolist(), [[2, 3], [2, 4]])
        query[:, 2:] = 1000
        np.testing.assert_array_equal(replay()[:, :2], expected[:, :2])
        w["recur"].fill(0)
        self.assertEqual(replay()[:, :2].tolist(), [[2, 3], [2, 3]])

    def test_final_loss_differentiates_all_weights(self):
        rng = np.random.default_rng(71)
        w = {name: rng.normal(0, .04, matrix.shape) for name, matrix in init(rng).items()}
        p = rng.normal(0, .1, (2, K, R))
        q = rng.normal(0, 2, (2, K, R))
        s = rng.normal(0, .1, (2, K, TOP, R))
        unary = rng.normal(0, .5, (2, K, TOP))
        teacher = np.zeros_like(unary)
        teacher[:, :, 0] = 1
        mask = np.zeros((2, K), bool)
        mask[:, -1] = True

        def run():
            return objective(w, p, q, s, unary, teacher, mask)

        _, grads = run()
        for name, grad in grads.items():
            i = np.abs(grad).argmax()
            old, eps = w[name].flat[i], 1e-5
            w[name].flat[i] = old + eps
            high = run()[0]
            w[name].flat[i] = old - eps
            low = run()[0]
            w[name].flat[i] = old
            self.assertAlmostEqual((high - low) / (2 * eps), grad.flat[i], delta=1e-7, msg=name)

    def test_export_is_bound_finite_and_exclusive(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "head"
            w = init(np.random.default_rng(19))
            export(path, w, bytes(range(32)))
            raw = path.read_bytes()
            self.assertEqual(len(raw), 80 + 4 * (3 * D * R + D * D))
            self.assertEqual(raw[16:48], bytes(range(32)))
            with self.assertRaises(FileExistsError):
                export(path, w, bytes(32))
            w["output"][0, 0] = np.nan
            with self.assertRaises(ValueError):
                export(path.with_suffix(".bad"), w, bytes(32))
