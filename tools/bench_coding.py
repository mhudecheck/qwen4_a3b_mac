#!/usr/bin/env python3
"""Time native single-request code generation and exercise the returned implementations."""
import argparse
import inspect
import json
from pathlib import Path
import re
import sqlite3
import statistics
import subprocess
import sys

from run_a3b import ASCII_PIECES, CONTRACTION, QwenTokenizer, chat_prompt, pretokenize


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
TASKS = {
    "edit": """Refactor this Python function to run in O(n) time and preserve first-seen order, including when a string is empty. Return the complete implementation of unique_names(names) in one Python code block.
def unique_names(names):
    result = []
    for name in names:
        if name not in result:
            result.append(name)
    return result""",
    "merge": "Implement merge_intervals(intervals) in Python. Merge overlapping closed intervals, including those that touch. Return sorted (start, end) tuples, leave the input untouched and handle an empty list. Give the complete function in one Python code block.",
    "sql": "SQLite table orders(customer TEXT, amount INTEGER). Return a SQL query listing customer, total amount, and dense rank by total descending. Exclude NULL amounts and handle tied totals. Order ties alphabetically. Give only the query in a fenced sql block.",
    "ranges": ("Implement a Python function byte_range(header, length) for a single HTTP byte range. "
               "Return (start, end) inclusive for bytes=N-M, bytes=N-, and bytes=-S. Clamp the end or suffix "
               "to the resource length. Raise ValueError for malformed input, multiple ranges, a zero suffix, "
               "a reversed range, or an unsatisfiable range. The resource length is a nonnegative integer. "
               "Return just the complete function in one Python code block."),
    "offsets": ("Update pretokenize(text) below to accept a keyword-only with_offsets=False parameter. "
                "Default iteration must stay identical. When with_offsets=True, yield (piece, start, end) "
                "tuples with Python character offsets. Preserve the ASCII fast path, Unicode handling, and "
                "existing names. Return only the complete revised function in a Python code block.\n\n"
                + inspect.getsource(pretokenize)),
}
PYTHON_CHECKS = {
    "ranges": """
for header, length, want in [
    ("bytes=0-0", 1, (0, 0)), ("bytes=3-99", 10, (3, 9)), ("bytes=4-", 8, (4, 7)),
    ("bytes=-3", 8, (5, 7)), ("bytes=-22", 8, (0, 7)), ("bytes=0-", 1, (0, 0)),
]:
    assert byte_range(header, length) == want
for header, length in [
    ("bytes=0-0", 0), ("bytes=-1", 0), ("bytes=8-", 8), ("bytes=5-4", 9),
    ("bytes=-0", 9), ("bytes=1-2,4-5", 9), ("words=1-2", 9), ("bytes=1-2x", 9),
    ("bytes=+", 9), ("bytes=--1", 9), ("bytes=-", 9),
]:
    try:
        byte_range(header, length)
    except ValueError:
        pass
    else:
        raise AssertionError(header)
""",
    "edit": """
for names, want in [([], []), (["", "x", "", "z", "x"], ["", "x", "z"]), (["b","a","b"], ["b","a"])]:
    assert unique_names(names) == want
class MeasuredName(str):
    comparisons = 0
    __hash__ = str.__hash__
    def __eq__(self, other):
        MeasuredName.comparisons += 1
        return super().__eq__(other)
names = [MeasuredName(str(i)) for i in range(512)]
assert unique_names(names + names) == names
assert MeasuredName.comparisons <= 12 * len(names)
""",
    "merge": """
for intervals, want in [([], []), ([(2, 3)], [(2, 3)]),
    ([(8, 9), (1, 4), (2, 3), (4, 6)], [(1, 6), (8, 9)]),
    ([(5, 6), (0, 1), (3, 4)], [(0, 1), (3, 4), (5, 6)])]:
    saved = list(intervals)
    assert merge_intervals(intervals) == want
    assert intervals == saved
""",
}


def offset_checks():
    texts = ["", "can't 123\n", "café ३२", "a\u0308b 🙂!!!\n", " A   B\r\n   ",
             "\x1c  あ", "Straße\tкафе", "1𝟘2"]
    fixtures = []
    for text in texts:
        start = 0
        spans = []
        for piece in pretokenize(text):
            spans.append((piece, start, start + len(piece)))
            start += len(piece)
        fixtures.append((text, spans))
    return f"""
for text, spans in {fixtures!r}:
    assert list(pretokenize(text)) == [piece for piece, _, _ in spans]
    assert list(pretokenize(text, with_offsets=True)) == spans
try:
    list(pretokenize("abc", True))
except TypeError:
    pass
else:
    raise AssertionError("with_offsets must be keyword-only")
"""


def check_python(source, task):
    # Start the interpreter before sealing it so dyld needs no file permissions
    # during evaluation. The child inherits pipes and no credentials or user files.
    runner = r"""
import ctypes, json, resource, sys, typing, collections, re, unicodedata
source, checks = json.load(sys.stdin)
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
sandbox = ctypes.CDLL("/usr/lib/libsandbox.dylib")
error = ctypes.c_char_p()
if sandbox.sandbox_init(b"(version 1)(deny default)(allow signal (target self))", 0, ctypes.byref(error)):
    sys.stderr.write("isolation failed: " + repr(error.value))
    sys.exit(2)
ns = {"re": re, "unicodedata": unicodedata}
exec(source, ns)
exec(checks, ns)
print("CHECKS PASSED")
"""
    if task == "offsets":
        setup = (f"ASCII_PIECES = re.compile({ASCII_PIECES.pattern!r}, {int(ASCII_PIECES.flags)})\n"
                 f"CONTRACTION = re.compile({CONTRACTION.pattern!r}, {int(CONTRACTION.flags)})\n")
        source = setup + source
        checks = offset_checks()
    else:
        checks = PYTHON_CHECKS[task]
    result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", runner],
                            cwd="/", env={"LC_ALL": "C"}, input=json.dumps([source, checks]),
                            capture_output=True, text=True, timeout=5)
    if "isolation failed:" in result.stderr:
        raise RuntimeError(result.stderr[-1000:])
    return result.returncode == 0 and result.stdout.splitlines()[-1:] == ["CHECKS PASSED"]


def check_output(task, answer):
    language = "sql" if task == "sql" else "python"
    match = re.search(r"```(?:" + language + r"|py)?[ \t]*\n(.*?)\n```", answer, re.S | re.I)
    code = match.group(1) if match else answer.removesuffix("<|im_end|>").strip()
    if task != "sql":
        try:
            return check_python(code, task)
        except subprocess.TimeoutExpired:
            return False
    with sqlite3.connect(":memory:") as db:
        db.executescript("""CREATE TABLE orders(customer TEXT, amount INTEGER);
            INSERT INTO orders VALUES ('a', 2), ('a', 3), ('a', NULL), ('b', 5),
                ('c', 1), ('e', -1), ('d', -1), ('z', NULL);""")
        allowed = {sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION}
        db.execute("PRAGMA query_only=ON")
        db.set_authorizer(lambda op, *_: sqlite3.SQLITE_OK if op in allowed else sqlite3.SQLITE_DENY)
        db.set_progress_handler(lambda: 1, 10000)
        try:
            expected = [("a", 5, 1), ("b", 5, 1), ("c", 1, 2), ("d", -1, 3), ("e", -1, 3)]
            return db.execute(code).fetchall() == expected
        except sqlite3.Error:
            return False


def benchmark(args):
    tokenizer = QwenTokenizer(MODELS / "Qwen4-35B-A3B-4bit-text/tokenizer.json")
    cmd = [str(args.engine.resolve()), "run", "--weights", str(args.weights.resolve()), "--engram",
           str(args.engram.resolve()), "--spec", args.spec, "--temp", "0", "--steps", str(args.tokens),
           "--max-context", str(args.context), "--prefill-chunk", "512", "--kv-cache", "q4"]
    if args.ane_ple:
        cmd.extend(["--ane-ple", str(args.ane_ple.resolve()), "--ane-min-rows", str(args.ane_min_rows)])
    if args.draft_shortlist_prior:
        cmd.extend(["--draft-shortlist-prior", str(args.draft_shortlist_prior.resolve())])
    if args.ane_draft_context:
        cmd.extend(["--ane-draft-context", str(args.ane_draft_context.resolve()),
                    "--ane-draft-min-rows", str(args.ane_draft_min_rows)])
    if args.prompt_lookup_width:
        cmd.extend(["--prompt-lookup-width", str(args.prompt_lookup_width)])
    if args.draft_screen:
        cmd.extend(["--draft-screen", str(args.draft_screen.resolve())])
    if args.consistent_verify:
        cmd.append("--consistent-verify")
    if args.matrix_delta_verify:
        cmd.append("--matrix-delta-verify")
    if args.min_draft_confidence:
        cmd += ["--min-draft-confidence", str(args.min_draft_confidence)]
    if args.spec != "none":
        cmd += ["--parallel-verify", "--draft-k", str(args.draft_k), "--shortlist", str(args.shortlist)]
    if args.spec in ("mtp", "dflash2"):
        default = "qwen4_a3b_4bit_mtp.q4m5" if args.spec == "mtp" else "qwen4_a3b_dflash2_q4.q4m5"
        cmd += ["--" + args.spec, str((args.draft_weights or MODELS / default).resolve())]
    rows = []
    for name in args.tasks:
        prompt = TASKS[name]
        ids = tokenizer.encode(chat_prompt(prompt) + "<think>\n\n</think>\n\n")
        for repeat in range(args.repeats + 1):
            result = subprocess.run(cmd + ["--tokens", ",".join(map(str, ids))],
                                    cwd=ROOT, text=True, capture_output=True, timeout=180)
            if result.returncode:
                raise RuntimeError(result.stderr[-1500:])
            output_ids = [int(v) for v in result.stdout.strip().split(",")]
            answer = tokenizer.decode(output_ids)
            timing = re.search(r"Decode (\d+) tokens: wall_ms=([\d.]+).*?decode_wall_tps=([\d.]+)", result.stderr)
            if not timing:
                raise RuntimeError("missing native decode timing")
            ane_rows = re.search(r"Neural Engine Engram rows: (\d+)", result.stderr)
            draft_rows = re.search(r"Neural Engine DFlash2 context rows: (\d+)", result.stderr)
            stopped = output_ids[-1] in (248044, 248046)
            if repeat:
                rows.append({"task": name, "repeat": repeat, "pass": check_output(name, answer) and stopped,
                             "stopped_at_eos": stopped,
                             "ane_ple_rows": int(ane_rows[1]) if ane_rows else 0,
                             "ane_draft_rows": int(draft_rows[1]) if draft_rows else 0,
                             "tokens": int(timing[1]), "wall_ms": float(timing[2]), "tps": float(timing[3]),
                             "output_ids": output_ids, "answer": answer})
    decode_seconds = sum(r["wall_ms"] for r in rows) / 1000
    passed = [r for r in rows if r["pass"]]
    return {"command": cmd, "tasks": {task: TASKS[task] for task in args.tasks}, "runs": rows,
            "all_pass": len(passed) == len(rows), "passed_runs": len(passed),
            "decoded_tokens_per_second": sum(r["tokens"] for r in rows) / decode_seconds,
            "passing_tokens_per_second": sum(r["tokens"] for r in passed) / decode_seconds,
            "median_tps": {task: statistics.median(r["tps"] for r in rows if r["task"] == task) for task in args.tasks}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ROOT / "build/qwen4_m5")
    parser.add_argument("--weights", type=Path, default=MODELS / "qwen4_a3b_hybrid_q3e.q4m5")
    parser.add_argument("--draft-weights", type=Path, help="override the native MTP or DFlash2 draft pack")
    parser.add_argument("--engram", type=Path, default=MODELS / "qwen4_a3b_4bit_v2.engram")
    parser.add_argument("--spec", choices=("none", "mtp", "dflash2", "ngram"), default="dflash2")
    parser.add_argument("--draft-k", type=int, choices=range(1, 8), default=3)
    parser.add_argument("--ane-min-rows", type=int, default=64, help="minimum number of rows to project on the Neural Engine")
    parser.add_argument("--ane-ple", type=Path, help="Core ML Engram projection exported from these weights")
    parser.add_argument("--ane-draft-context", type=Path, help="Core ML context projections exported from the DFlash2 weights")
    parser.add_argument("--ane-draft-min-rows", type=int, default=1, help="minimum context rows for DFlash2 Neural Engine projection")
    parser.add_argument("--prompt-lookup-width", type=int, default=0,
                        help="maximum greedy prompt-copy verification width (0 disables it, 16..128 enables it)")
    parser.add_argument("--consistent-verify", action="store_true",
                        help="use consistent verifier arithmetic across draft widths")
    parser.add_argument("--draft-screen", type=Path, help="projected vocabulary catalog for greedy DFlash2 drafts")
    parser.add_argument("--matrix-delta-verify", action="store_true",
                        help="use SIMD matrix projection for seven or eight DeltaNet verifier rows")
    parser.add_argument("--min-draft-confidence", type=float, default=0.0)
    parser.add_argument("--draft-shortlist-prior", type=Path, help="optional DFlash2 draft token ID prior")
    parser.add_argument("--shortlist", type=int, default=32768)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=["edit", "merge", "sql"])
    parser.add_argument("--tokens", type=int, default=768)
    parser.add_argument("--context", type=int, default=32768)
    args = parser.parse_args()
    if args.repeats < 1 or args.tokens < 2:
        parser.error("use at least one timed repeat and two output tokens")
    report = benchmark(args)
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["all_pass"] else 1)
