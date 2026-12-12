"""Corpus isolation, native trace parsing, selector replay, and sparse checkpoint edits."""

from collections import Counter
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS / "draft_distill"))
from collect import TASKS, corpus


class CorpusTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang++"), "native collector requires clang++")
    def test_exact_allowlist(self):
        with tempfile.TemporaryDirectory() as root:
            exe = Path(root) / "check"
            source = Path(__file__).with_name("draft_capture.cpp")
            flags = []
            if sys.platform == "darwin":
                sdk = subprocess.check_output(["make", "-s", "print-sdkroot"], cwd=TOOLS.parent, text=True)
                flags.extend(["-isysroot", sdk.strip()])
            subprocess.run(["clang++", *flags, "-std=c++20", "-I", TOOLS, source, "-o", exe], check=True)
            subprocess.run([exe, root], check=True)

    def test_disjoint_corpus(self):
        counts = Counter((row["domain"], row["split"]) for row in corpus())
        for domain in ("python", "javascript", "sql", "general"):
            self.assertEqual(counts[domain, "train"], 16)
            self.assertEqual(counts[domain, "validation"], 4)

    def test_reject_benchmark_or_cross_split_overlap(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bad.tsv"
            path.write_text("train\tpython\t" + next(iter(TASKS.values()))["prompt"])
            with self.assertRaises(ValueError):
                corpus(path)
            text = "Create a small game about a field of sunflowers"
            path.write_text(f"train\tpython\t{text}\nvalidation\tgeneral\t{text}")
            with self.assertRaises(ValueError):
                corpus(path)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "offline distillation requires NumPy")
class DistillTests(unittest.TestCase):
    def test_record_causal_rows_and_truncation(self):
        from records import dataset, RECORD, H, G, R
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "0.bin"
            record = RECORD.pack(0x31464451, 17, 42, 2, 3, 1)
            record += (31).to_bytes(4, "little")
            record += bytes(4 * (3 * H + 3 * G + 4 * R + 32))
            record += b"".join(i.to_bytes(4, "little") for i in range(16)) * 2
            path.write_bytes(record)
            examples = [{"split": "validation"}]
            data, ids, widths, hits = dataset(path.parent, examples)
            self.assertEqual(data["causal"].tolist(), [True, False])
            self.assertEqual(ids[data["prev"]].tolist(), [42, 31])
            self.assertEqual(widths.tolist(), [2])
            self.assertEqual(hits.tolist(), [0])
            path.write_bytes(record[:-1])
            with self.assertRaises(ValueError):
                dataset(path.parent, examples)

    def test_confidence_follows_rejected_draft(self):
        import numpy as np
        from fit import replay
        d = dict(step=np.array([0, 1, 0]), prev=np.array([0, 2, 0]),
                 gold=np.array([2, 1, 1]), ids=np.array([[1, 2]] * 3))
        # Path goes through token 1 on the first miss. Conditioning on the
        # teacher's token 2 would give a tie and drop the second proposal.
        hits, width = replay(d, np.arange(3), np.zeros((3, 2)), np.ones((3, 1)),
                             np.array([[1.], [1.], [0.]]), np.array([[0.], [10.], [0.]]), 0.6)
        self.assertEqual(hits.tolist(), [0, 1])
        self.assertEqual(width.tolist(), [2, 1])

    def test_adam_duplicate_rows(self):
        import numpy as np
        from fit import Adam
        opt = Adam(np.zeros((3, 1), np.float32), 0.1)
        opt.step(np.array([[1.0], [-2.0], [2.0]]), np.array([1, 2, 2]))
        np.testing.assert_allclose(opt.x.ravel(), [0., -0.1, 0.], atol=1e-7)

    def test_reject_selector_rebinding_and_bad_indices(self):
        import numpy as np
        from pack_draft_biases import apply_selector

        class Offsets(dict):
            @property
            def files(self):
                return list(self)

        offsets = Offsets(projection=np.zeros((256, 2048), "<f2"),
                          draft_sha256=np.zeros(32, "u1"), head_sha256=np.zeros(32, "u1"),
                          pred_ids=np.array([3, 3]), succ_ids=np.array([4]),
                          pred=np.zeros((2, 256), "<f2"), succ=np.zeros((1, 256), "<f2"))
        offsets["4d"] = None
        entries = {}
        start = 0
        for name, rows, cols in (("hidden_projection.weight", 256, 2048),
                                 ("predecessor_codebook", 248320, 256),
                                 ("successor_codebook", 248320, 256)):
            size = rows * cols * 2
            entries["candidate_selector." + name] = (name, rows, cols, 0, 0, 0, 0, start, size, 1, 2)
            start += size
        with tempfile.TemporaryFile() as out:
            with self.assertRaisesRegex(ValueError, "binding mismatch"):
                apply_selector(out, entries, offsets, 0, start, b"x" * 32, bytes(32))
            for ids in ([3, 3], [-1, 3], [3, 248320], [4, 2]):
                offsets["pred_ids"] = np.array(ids)
                with self.assertRaisesRegex(ValueError, "invalid selector rows"):
                    apply_selector(out, entries, offsets, 0, start, bytes(32), bytes(32))
            offsets["pred_ids"] = np.array([1, 4])
            offsets["pred"][0, 4] = 3.5
            apply_selector(out, entries, offsets, 0, start, bytes(32), bytes(32))
            out.seek(256 * 2048 * 2 + 512 + 8)
            self.assertEqual(out.read(2), np.float16(3.5).tobytes())

    def test_gradient_of_conditional_kl(self):
        import numpy as np
        from fit import Fit, log_probs
        from records import H, R, G
        rng = np.random.default_rng(19)

        def sample(*shape):
            return rng.normal(0, 0.05, shape)

        fit = Fit.__new__(Fit)
        fit.d = dict(prev=np.array([0]), cur=sample(1, G), lag=sample(1, G),
                     hidden=sample(1, H), dyn=sample(1, R), query=sample(1, R))
        fit.ids = np.array([[0, 1]])
        fit.lm, fit.norm, fit.base = sample(2, H), sample(H), sample(2, H)
        fit.project, fit.unary = sample(R, H), sample(1, 2)
        fit.logp, fit.duplicate = log_probs(sample(1, 2)), np.array([False])
        weights = [sample(1, R), sample(2, R), sample(R, H), sample(H, G)]
        rows = np.array([0])

        def loss():
            logits = fit.predict(rows, weights)[0]
            return (np.exp(fit.logp) * (fit.logp - log_probs(logits))).sum()

        for x, grad in zip(weights, fit.predict(rows, weights, backward=True)):
            i = abs(grad).argmax()
            old = x.flat[i]
            eps = 1e-5
            x.flat[i] = old + eps
            high = loss()
            x.flat[i] = old - eps
            low = loss()
            x.flat[i] = old
            self.assertAlmostEqual((high - low) / (2 * eps), grad.flat[i], delta=1e-8)
