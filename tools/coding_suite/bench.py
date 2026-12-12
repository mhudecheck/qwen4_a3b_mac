"""Measure the 36 fixed tasks on the local Pi adapter, or audit an existing result table."""

import argparse
import csv
import hashlib
import http.client
import json
import math
import random
import re
import sys
import time
from contextlib import ExitStack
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


def complete(port, task, seed, code_only=False, *, stop_after_code_block=False, approx_head=False):
    body = {
        "model": MODEL,
        "messages": messages(task, code_only),
        "temperature": 0,
        "reasoning_effort": "none",
        "max_tokens": MAX_TOKENS,
        "seed": seed,
    }
    if approx_head:
        body["bench_approx_head"] = True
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


def paired_order(paired, reverse=False):
    tasks = list(enumerate(TASKS.values()))
    if reverse:
        tasks.reverse()
    for n, (i, task) in enumerate(tasks):
        # Control then candidate on odd-numbered tasks. Reverse the next pair.
        for arm in ((n % 2, 1 - n % 2) if paired else (0,)):
            yield i, task, arm


def capture(port, log, out, code_only=False, *, paired_stat=None, candidate_out=None, reverse=False):
    if bool(paired_stat) != bool(candidate_out):
        raise ValueError("Paired capture requires a worker statistic and both output paths")
    if not CHECK_JS.is_file() or sys.version_info < (3, 11):
        raise SystemExit("Run make test-coding-suite with Python 3.11 or newer first.")
    with log.open("rb") as stream, ExitStack() as stack:
        files = [stack.enter_context(path.open("x", encoding="utf-8", newline=""))
                 for path in (out, candidate_out) if path is not None]
        writers = {}
        for i, task, arm in paired_order(paired_stat, reverse):
            stream.seek(0, 2)
            if arm and paired_stat == "pair_trial":
                response = complete(port, task, 836400 + i, code_only, approx_head=True)
            else:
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
            if paired_stat:
                if stats.get(paired_stat) != str(arm):
                    raise ValueError(f"Missing or out-of-order {paired_stat} in native timing")
                if paired_stat == "chain_enabled":
                    for field in ("chained", "reused"):
                        row[field] = stats[field]
            if arm not in writers:
                writers[arm] = csv.DictWriter(files[arm], fieldnames=row, lineterminator="\n")
                writers[arm].writeheader()
            writers[arm].writerow(row)
            files[arm].flush()
            label = (" candidate" if arm else " control") if paired_stat else ""
            print(f"{i + 1}/{len(TASKS)} {task['id']}{label} passed={row['passed']}", flush=True)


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


def paired_change(control, trial, repeats=()):
    """Estimate throughput change on identical output by resampling whole task pairs."""
    rounds = [(control, trial), *repeats]
    for a, b in rounds:
        if a is not control:
            compare(a, control)
        compare(b, control)
        for rows in (a, b):
            for row in rows.values():
                t = float(row["release_ms"])
                if not math.isfinite(t) or t <= 0:
                    raise ValueError("Paired measurements need positive finite timings")
    # Cluster repeated observations by task ID even if the catalog was reversed.
    pairs = [(sum(float(a[k]["release_ms"]) for a, _ in rounds),
              sum(float(b[k]["release_ms"]) for _, b in rounds)) for k in control]

    def effect(sample):
        return 100 * (sum(a for a, _ in sample) / sum(b for _, b in sample) - 1)

    rng = random.Random(20261211)
    estimates = sorted(effect(rng.choices(pairs, k=len(pairs))) for _ in range(10_000))
    wins = sum(a > b for a, b in pairs)
    print(f"Paired throughput {effect(pairs):+.3f}%, task bootstrap 95% interval "
          f"[{estimates[250]:+.3f}%, {estimates[9750]:+.3f}%], {wins}/{len(pairs)} faster")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--csv", type=Path, help="Audit a release table offline")
    mode.add_argument("--server-log", type=Path, help="Read new timings from the adapter stderr log")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--out", type=Path, help="New CSV to create in live mode")
    p.add_argument("--compare", type=Path, help="Require parity with this release CSV")
    p.add_argument("--code-only", action="store_true", help="Run the separate single-block system-prompt variant")
    p.add_argument("--paired-stat", choices=("chain_enabled", "pair_trial"),
                   help="Require alternating control and trial requests on a diagnostic worker")
    p.add_argument("--candidate-out", type=Path, help="Second output in paired capture mode")
    p.add_argument("--paired-csv", type=Path, help="Compare an offline candidate to --csv as paired trials")
    p.add_argument("--reverse-order", action="store_true",
                   help="Run task pairs in reverse catalog order while retaining per-task seeds")
    p.add_argument("--repeat-pair", type=Path, nargs=2, action="append", default=[],
                   metavar=("CONTROL", "TRIAL"), help="Pool another paired round by task ID")
    args = p.parse_args()
    if args.repeat_pair and not args.paired_csv:
        p.error("--repeat-pair requires --paired-csv")
    if args.reverse_order and not args.paired_stat:
        p.error("--reverse-order requires --paired-stat")
    if bool(args.paired_stat) != bool(args.candidate_out) or (args.paired_stat and not args.server_log):
        p.error("--paired-stat and --candidate-out require live capture together")
    if args.paired_csv and not args.csv:
        p.error("--paired-csv requires --csv")
    if args.code_only and not args.server_log:
        p.error("--code-only requires a live benchmark")
    if bool(args.server_log) != bool(args.out):
        p.error("--server-log and --out must be used together")
    reference = load(args.compare) if args.compare else None
    if args.server_log:
        capture(args.port, args.server_log, args.out, args.code_only,
                paired_stat=args.paired_stat, candidate_out=args.candidate_out, reverse=args.reverse_order)
    rows = load(args.csv or args.out)
    report(rows)
    if reference is not None:
        compare(rows, reference)
    if args.candidate_out or args.paired_csv:
        candidate = load(args.candidate_out or args.paired_csv)
        report(candidate)
        paired_change(rows, candidate, [(load(a), load(b)) for a, b in args.repeat_pair])


if __name__ == "__main__":
    main()
