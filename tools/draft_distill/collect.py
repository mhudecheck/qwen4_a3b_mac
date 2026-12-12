#!/usr/bin/env python3
"""Collect greedy teacher states from a local, explicitly enabled native collector."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from coding_suite.catalog import TASKS

MODEL = "qwen4-35b-a3b-kitani-uncensored"
LANGUAGES = {"python": "Python 3", "javascript": "JavaScript", "sql": "SQLite"}


def phrases(text):
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + 8]) for i in range(len(words) - 7)}


def corpus(path=HERE / "prompts.tsv"):
    blocked = set().union(*(phrases(t["prompt"]) for t in TASKS.values()))
    examples = []
    with path.open() as stream:
        for split, domain, question in csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
            words = phrases(question)
            if not words or words & blocked or split not in ("train", "validation"):
                raise ValueError(f"Invalid or overlapping example {len(examples)}")
            blocked.update(words)
            if domain == "general":
                prompt = f"{question} Keep the answer under 130 words."
            else:
                prompt = f"In {LANGUAGES[domain]}, {question} Return one fenced code block without commentary."
            examples.append(dict(split=split, domain=domain, prompt=prompt))
    return examples


def prepare(root, examples):
    from run_a3b import QwenTokenizer, default_mlx_dir
    from serve_openai import format_qwen_prompt

    tok = QwenTokenizer(default_mlx_dir() / "tokenizer.json")
    root.mkdir(mode=0o700)
    for i, example in enumerate(examples):
        messages = [dict(role="user", content=example["prompt"])]
        ids = tok.encode(format_qwen_prompt(messages, disable_thinking=True))
        (root / f"{i}.ids").write_text(" ".join(map(str, ids)) + "\n")
    (root / "manifest.json").write_text(json.dumps(examples, indent=2) + "\n")


def collect(root, examples, start, end):
    if examples != json.loads((root / "manifest.json").read_text()):
        raise ValueError("Prepared corpus has changed")
    for i in range(start, end):
        tape = root / f"{i}.bin"
        if tape.exists():
            raise FileExistsError(tape)
        messages = [dict(role="user", content=examples[i]["prompt"])]
        request = dict(model=MODEL, messages=messages, temperature=0, reasoning_effort="none",
                       max_tokens=288, seed=918200 + i)
        req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
                                     json.dumps(request).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as response:
            result = json.load(response)
        usage, choice = result["usage"], result["choices"][0]
        length = len((root / f"{i}.ids").read_text().split())
        if result["model"] != MODEL or usage["prompt_tokens"] != length or not tape.stat().st_size:
            raise ValueError(f"Check native collector, model and tokenizer for example {i}")
        digest = hashlib.sha256(choice["message"]["content"].encode()).hexdigest()
        print(i, usage["completion_tokens"], choice["finish_reason"], digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "collect"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()
    data = corpus()
    if args.action == "prepare":
        prepare(args.directory, data)
    else:
        end = args.end if args.end is not None else len(data)
        if not 0 <= args.start < end <= len(data):
            parser.error("Invalid example range")
        collect(args.directory, data, args.start, end)
