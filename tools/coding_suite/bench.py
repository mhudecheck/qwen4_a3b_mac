"""Measure the 36 fixed tasks on the local Pi adapter, or audit an existing result table."""

import argparse
import csv
import hashlib
import http.client
import json
import math
import re
import sys
import time
from pathlib import Path

from catalog import TASKS
from validate import CHECK_JS, check

MODEL = "qwen4-35b-a3b-kitani-uncensored"
MAX_TOKENS = 768


CODE_ONLY = (
    "Return exactly one fenced code block containing the complete solution. "
    "Do not include tests, example calls, explanations or alternative versions. "
    "Use only the supplied table and column names in SQL. End the reply immediately after the closing fence."
)
PHASES = ("draft", "target", "commit")
TRACE_FIELDS = ("cycles", "proposed", "accepted", "timed_cycles", "selector_ms", "ane_call_ms",
                "ane_exposed_ms", "slot_ms") + tuple(
    f"{phase}_{metric}" for phase in PHASES for metric in ("setup_ms", "queue_ms", "resume_ms", "gpu_ms", "batches")
)


def messages(task, code_only):
    prefix = [{"role": "system", "content": CODE_ONLY}] if code_only else []
    return prefix + [{"role": "user", "content": task["prompt"]}]


def complete(port, task, seed, code_only=False, *, stop_after_code_block=False):
    body = {
        "model": MODEL,
        "messages": messages(task, code_only),
        "temperature": 0,
        "reasoning_effort": "none",
        "max_tokens": MAX_TOKENS,
        "seed": seed,
    }
    if stop_after_code_block:
        body["stop_after_code_block"] = True
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        reply = conn.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"{task['id']} received HTTP {reply.status}")
        return json.load(reply)
    finally:
        conn.close()


def timing(lines, usage, finish="stop"):
    # Only match a complete, single-pass record for this answer. Do not attribute
    # recovery passes or a nearby client's decode time to the current request.
    key = f"[serve_openai] prompt={usage['prompt_tokens']} gen={usage['completion_tokens']} STATS "
    records = [line for line in lines if line.startswith("[serve_openai] prompt=")]
    if len(records) != 1 or not records[0].startswith(key) or records[0].count(" STATS ") != 1:
        raise ValueError("Ambiguous or missing native timing. Use a dedicated, idle Pi adapter.")
    stats = dict(re.findall(r"\b(\w+)=([\d.]+)", records[0]))
    if int(stats.get("context_parked", 0)) or int(stats.get("prefill_new", usage["prompt_tokens"])) != usage["prompt_tokens"]:
        raise ValueError("Coding measurements require a fresh prefill for every task")
    # Prefill predicts the first token. Decode counts the final EOS, which
    # the adapter strips. A length-capped response has no EOS to offset it.
    emitted = usage["completion_tokens"]
    if finish not in ("stop", "length") or (finish == "length" and emitted != MAX_TOKENS):
        raise ValueError("Unexpected finish reason or completion length")
    if int(stats["decoded"]) != emitted - int(finish == "length"):
        raise ValueError("Native and HTTP token counts differ")
    return stats


def capture(port, log, out, code_only=False):
    if not CHECK_JS.is_file() or sys.version_info < (3, 11):
        raise SystemExit("Run make test-coding-suite with Python 3.11 or newer first.")
    with log.open("rb") as stream, out.open("x", encoding="utf-8", newline="") as output:
        for i, task in enumerate(TASKS.values()):
            stream.seek(0, 2)
            response = complete(port, task, 836400 + i, code_only)
            # The adapter writes its timing line immediately after sending the JSON.
            raw = b""
            for _ in range(100):
                raw += stream.read()
                if b"[serve_openai] prompt=" in raw and raw.endswith(b"\n"):
                    break
                time.sleep(0.01)
            choice = response["choices"][0]
            answer, finish = choice["message"]["content"], choice["finish_reason"]
            stats = timing(raw.decode("utf-8", errors="replace").splitlines(), response["usage"], finish)
            if not isinstance(answer, str):
                raise ValueError(f"{task['id']} returned no text")
            row = {
                "task": task["id"],
                "language": task["language"],
                "split": task["split"],
                "passed": int(check(task["id"], answer, finish)),
                "finish": finish,
                "decoded_tokens": stats["decoded"],
                "release_ms": stats["wall_ms"],
                "release_gpu_tps": stats["decode_gpu_tps"],
                "reply_sha256": hashlib.sha256(answer.encode()).hexdigest(),
            }
            for field in ("prefill_new", "prefill_tps", "avg_toks", "accept_rate",
                          "ane_draft_rows", "ane_ple_rows", "loop_break"):
                row[field] = stats.get(field, "")
            row["prompt_policy"] = "code-only" if code_only else "original"
            row["fence_lines"] = sum(line.startswith("```") for line in answer.splitlines())
            if "timed_cycles" in stats:
                for field in TRACE_FIELDS:
                    row[field] = stats[field]
            if i == 0:
                writer = csv.DictWriter(output, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            output.flush()
            print(f"{i + 1}/{len(TASKS)} {task['id']} passed={row['passed']}", flush=True)


def load(path):
    with path.open(encoding="utf-8", newline="") as f:
        items = list(csv.DictReader(f))
    rows = {r["task"]: r for r in items}
    if len(rows) != len(items) or rows.keys() != TASKS.keys():
        raise ValueError(f"{path} must contain each of the 36 tasks exactly once")
    for name, row in rows.items():
        if any(row[k] != TASKS[name][k] for k in ("language", "split")):
            raise ValueError(f"{name} has the wrong language or split")
        if row["passed"] not in ("0", "1") or (row["passed"] == "1" and row["finish"] != "stop"):
            raise ValueError(f"{name} has an invalid verdict")
        if not re.fullmatch("[a-f0-9]{64}", row["reply_sha256"]):
            raise ValueError(f"{name} has an invalid reply digest")
        if int(row["decoded_tokens"]) <= 0:
            raise ValueError(f"{name} has no output tokens")
    return rows


def metrics(rows, *arms):
    tokens = good = passed = 0
    wall = gpu = 0.0
    for prefix in arms:
        for r in rows:
            n = int(r["decoded_tokens"])
            ms = float(r[prefix + "_ms"])
            rate = float(r[prefix + "_gpu_tps"])
            if not (0 < ms < math.inf and 0 < rate < math.inf):
                raise ValueError(f"Invalid {prefix} timing on {r['task']}")
            tokens += n
            passed += int(r["passed"])
            good += n * int(r["passed"])
            wall += ms / 1000
            gpu += n / rate
    return passed, tokens, wall, gpu, tokens / wall, good / wall, tokens / gpu


def report(rows):
    print("Run / subset               Pass   Tokens   Wall s    GPU s  Wall t/s  Pass t/s   GPU t/s")
    first = next(iter(rows.values()))
    prefixes = [k[:-3] for k in first if k.endswith("_ms") and k != "release_ms" and k[:-3] + "_gpu_tps" in first]
    runs = {prefix: [prefix] for prefix in prefixes}
    for side in ("control", "candidate"):
        rounds = [p for p in prefixes if re.fullmatch(side + r"\d+", p)]
        if len(rounds) > 1:
            runs[side + " pooled"] = rounds
    runs["release"] = ["release"]
    for label in [*runs, "train", "holdout", "python", "javascript", "sqlite"]:
        arms = runs.get(label, ["release"])
        group = [r for r in rows.values() if label in runs or label in (r["language"], r["split"])]
        passed, n, wall, gpu, rate, good, gpu_rate = metrics(group, *arms)
        print(
            f"{label:<25} {passed:2}/{len(group) * len(arms)} {n:8} {wall:8.2f} {gpu:8.2f} {rate:9.2f} {good:9.2f} {gpu_rate:9.2f}"
        )


def compare(rows, reference):
    keys = ("reply_sha256", "decoded_tokens", "finish", "passed")
    changed = [name for name, row in rows.items() if any(row[k] != reference[name][k] for k in keys)]
    if changed:
        raise SystemExit("Differences in reply, length, finish or verdict for " + ", ".join(changed))
    print(f"All {len(rows)} replies, lengths, finish reasons and verdicts match.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--csv", type=Path, help="Audit a release table offline")
    mode.add_argument("--server-log", type=Path, help="Read new timings from the adapter stderr log")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--out", type=Path, help="New CSV to create in live mode")
    p.add_argument("--compare", type=Path, help="Require parity with this release CSV")
    p.add_argument("--code-only", action="store_true", help="Run the separate single-block system-prompt variant")
    args = p.parse_args()
    if args.code_only and not args.server_log:
        p.error("--code-only requires a live benchmark")
    if bool(args.server_log) != bool(args.out):
        p.error("--server-log and --out must be used together")
    reference = load(args.compare) if args.compare else None
    if args.server_log:
        capture(args.port, args.server_log, args.out, args.code_only)
    rows = load(args.csv or args.out)
    report(rows)
    if reference is not None:
        compare(rows, reference)


if __name__ == "__main__":
    main()
