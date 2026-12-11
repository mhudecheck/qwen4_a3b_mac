#!/usr/bin/env python3
"""Write Qwen punctuation token IDs for the optional DFlash2 coding shortlist."""
import argparse
from pathlib import Path

from run_a3b import QwenTokenizer


def syntax_prior(tokenizer, minimum, limit):
    if minimum < 0 or limit < 1:
        raise ValueError("minimum ID must be nonnegative and limit must be positive")
    result = []
    for token_id in sorted(tokenizer.vocab.values()):
        if token_id < minimum or token_id in tokenizer.special_ids:
            continue
        piece = tokenizer.token_bytes(token_id)
        if (0 < len(piece) <= 8 and piece.isascii() and piece.strip()
                and not any(char.isalnum() for char in piece.decode("ascii"))):
            result.append(token_id)
            if len(result) == limit:
                break
    if not result:
        raise ValueError("no matching punctuation tokens in the supplied vocabulary")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True, help="Qwen BPE tokenizer.json")
    parser.add_argument("--output", type=Path, required=True, help="new whitespace-separated token ID file")
    parser.add_argument("--minimum-id", type=int, default=32768, help="start above the numeric shortlist fill")
    parser.add_argument("--limit", type=int, default=2048)
    args = parser.parse_args()
    try:
        prior = syntax_prior(QwenTokenizer(args.tokenizer), args.minimum_id, args.limit)
        with args.output.open("x", encoding="ascii") as output:
            output.write("".join(f"{token_id}\n" for token_id in prior))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
