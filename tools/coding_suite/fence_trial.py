"""Measure the explicit one-block stop without changing the prompts or validator.

A stopped generation may end before the worker sends native timing. This variant
reports client-visible duration including prompt processing and HTTP overhead.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import time

from bench import TASKS, check, complete


def capture(port, out):
    passed = held = 0
    with out.open("x", encoding="utf-8", newline="") as stream:
        for i, task in enumerate(TASKS.values()):
            start = time.perf_counter()
            reply = complete(port, task, 836400 + i, stop_after_code_block=True)
            seconds = time.perf_counter() - start
            choice = reply["choices"][0]
            answer, finish = choice["message"]["content"], choice["finish_reason"]
            ok = int(check(task["id"], answer, finish))
            passed += ok
            held += ok * (task["split"] == "holdout")
            row = dict(task=task["id"], language=task["language"], split=task["split"], passed=ok,
                       finish=finish, completion_tokens=reply["usage"]["completion_tokens"],
                       client_seconds=f"{seconds:.4f}", reply_sha256=hashlib.sha256(answer.encode()).hexdigest(),
                       fence_lines=sum(line.startswith("```") for line in answer.splitlines()))
            if not i:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(i+1, row["task"], ok, flush=True)
    print("Passed", passed, "of", len(TASKS), "including", held, "held out")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--port", type=int, default=8080)
    args.add_argument("--out", required=True, type=Path)
    config = args.parse_args()
    capture(config.port, config.out)
