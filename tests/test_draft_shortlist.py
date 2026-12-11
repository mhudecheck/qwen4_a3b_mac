import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from make_draft_shortlist import syntax_prior


class Vocabulary:
    pieces = {0: b"\x80", 201: b"\n ", 7: b");", 35: b"x(", 82: b":**",
              123: b"\n}", 59: b"~~~~~~~~~", 85: bytes([96]) * 3, 111: b"(0)"}
    vocab = {v: k for k, v in pieces.items()}
    special_ids = {85}
    token_bytes = pieces.__getitem__


class DraftPriorTests(unittest.TestCase):
    def test_sorted_base_vocabulary_punctuation(self):
        self.assertEqual(syntax_prior(Vocabulary(), 7, 256), [7, 82, 123])
        self.assertEqual(syntax_prior(Vocabulary(), 8, 1), [82])

    def test_invalid_parameters_or_empty_selection(self):
        for minimum, limit in ((-1, 3), (0, 0), (222, 10)):
            with self.subTest(minimum=minimum, limit=limit), self.assertRaises(ValueError):
                syntax_prior(Vocabulary(), minimum, limit)
