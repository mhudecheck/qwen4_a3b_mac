"""Exercise the collection-to-benchmark chain with tiny files and no live service."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "draft_distill"))
import refit


class RefitTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.tapes = self.root / "tapes"
        self.tapes.mkdir()
        self.output = self.root / "fit"
        self.inputs = dict(target=self.root / "target model", draft=self.root / "draft", screen=self.root / "screen")
        for key, path in self.inputs.items():
            path.write_bytes(key.encode() + b":unchanged language head")
        self.outputs = dict(self.inputs, draft=self.output / "draft.q4m5", screen=self.output / "screen.q4ds")
        self.examples = [{"split": "train"}, {"split": "validation"}]
        (self.tapes / "manifest.json").write_text(json.dumps(self.examples))
        for i in range(len(self.examples)):
            (self.tapes / f"{i}.ids").write_text(f"{i} 22 23\n")
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(mock.patch.object(refit.collect, "corpus", return_value=self.examples))

    def capture(self):
        def record(root, examples, start, end):
            self.assertEqual((start, end), (0, len(examples)))
            for i in range(start, end):
                (root / f"{i}.bin").write_bytes(bytes([i]))

        with mock.patch.object(refit, "worker", return_value=("11", "12")), \
                mock.patch.object(refit.collect, "collect", side_effect=record):
            refit.capture(self.tapes, self.inputs)

    def train(self, noop=False):
        def fit_command(command, check):
            self.assertTrue(check)
            self.assertEqual(command[command.index("--target") + 1], self.inputs["target"])
            self.assertEqual(command[command.index("--epochs") + 1], "2")
            self.output.mkdir()
            (self.output / "epoch-2.npz").write_bytes(b"new offsets")

        def pack(draft, screen, offsets, output_draft, output_screen):
            self.assertEqual(offsets.name, "epoch-2.npz")
            output_draft.write_bytes(draft.read_bytes() + (b"" if noop else offsets.read_bytes()))
            output_screen.write_bytes(screen.read_bytes() + b"rebound")

        with mock.patch.object(refit.subprocess, "run", side_effect=fit_command), \
                mock.patch.dict(sys.modules, {"pack_draft_biases": mock.Mock(pack=pack)}):
            refit.fit(self.tapes, self.inputs, self.output, 2, 1.0)

    def test_complete_chain_and_substitution(self):
        self.capture()
        self.train()
        with mock.patch.object(refit, "worker") as worker:
            refit.verify(self.tapes, self.outputs, self.output, True)
            worker.assert_called_once_with(self.outputs, False)
        with self.assertRaisesRegex(ValueError, "Fitted draft"):
            refit.verify(self.tapes, self.inputs, self.output, False)
        for artifact in [*self.outputs.values(), self.output / "epoch-2.npz",
                         self.tapes / "0.bin", self.tapes / "1.ids"]:
            with self.subTest(file=artifact.name):
                old = artifact.read_bytes()
                artifact.write_bytes(bytes([old[0] ^ 1]) + old[1:])
                with self.assertRaises(ValueError):
                    refit.verify(self.tapes, self.outputs, self.output, False)
                artifact.write_bytes(old)

    def test_refuse_existing_or_partial_capture(self):
        (self.tapes / "1.bin").write_bytes(b"old")
        with self.assertRaisesRegex(ValueError, "missing .bin"):
            refit.capture(self.tapes, self.inputs)
        (self.tapes / "1.bin").unlink()
        self.capture()
        with self.assertRaises(FileExistsError):
            self.capture()
        (self.tapes / "1.bin").unlink()
        with self.assertRaisesRegex(ValueError, "missing .bin"):
            self.train()

    def test_refuse_relabelled_target_even_with_identical_head(self):
        self.capture()
        target = self.inputs["target"]
        target.write_bytes(target.read_bytes().replace(b"target", b"other!"))
        with self.assertRaisesRegex(ValueError, "target SHA-256 mismatch"):
            self.train()
        self.assertFalse(self.output.exists())

    def test_refuse_noop_or_unbound_fit(self):
        self.capture()
        with self.assertRaisesRegex(ValueError, "must differ"):
            self.train(noop=True)
        with self.assertRaises(FileNotFoundError):
            refit.verify(self.tapes, self.outputs, self.output, False)

    def test_require_stable_worker(self):
        with mock.patch.object(refit, "worker", side_effect=[("1", "2"), ("1", "3")]), \
                mock.patch.object(refit.collect, "collect"):
            with self.assertRaisesRegex(ValueError, "Worker or model files changed"):
                refit.capture(self.tapes, self.inputs)
        self.assertFalse((self.tapes / refit.CAPTURE).exists())

    def test_worker_relative_paths_and_mapping(self):
        (self.root / "link").symlink_to(self.inputs["draft"])
        command = (f"build/qwen4_draft_collect serve --stream --weights target model --dflash2 link "
                   f"--draft-screen {self.inputs['screen']} --spec dflash2 --parallel-verify "
                   "--draft-k 7 --min-draft-confidence 0.45")
        refit.check_command(command, self.root, self.inputs, True)
        for bad in (command.replace("target model", "other"), command.replace("0.45", "0.4"),
                    command.replace("qwen4_draft_collect", "qwen4_m5"), command + " --draft-k 7"):
            with self.assertRaises(ValueError):
                refit.check_command(bad, self.root, self.inputs, True)
        responses = ["p11", "12 11", command, f"n{self.root}", "i999"]
        with mock.patch.object(refit.subprocess, "check_output", side_effect=responses):
            with self.assertRaisesRegex(ValueError, "mappings"):
                refit.worker(self.inputs, True)
