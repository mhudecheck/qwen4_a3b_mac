#!/usr/bin/env python3
"""Run text-quality checks and a short, repeatable speed comparison on a local chat endpoint."""

import argparse
import json
import sqlite3
import statistics
import time
from urllib.request import Request, urlopen


def query_matches(text):
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE sales(team TEXT, amount INT);
            INSERT INTO sales VALUES ('north',7), ('east',3), ('west',8),
                                     ('north',4), ('east',2), ('west',3);
        """)
        db.execute("PRAGMA query_only=ON")
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
        db.set_authorizer(lambda op, *_: sqlite3.SQLITE_OK if op in allowed else sqlite3.SQLITE_DENY)
        db.set_progress_handler(lambda: 1, 10000)
        return db.execute(text).fetchall() == [("north", 11), ("west", 11)]


def correct_call(message):
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        return False
    fn = calls[0]["function"]
    return fn["name"] == "lookup_order" and json.loads(fn["arguments"]) == {"order_id": "AB-417"}


def evaluate(endpoint, model, repeats):
    def chat(prompt, limit, **extra):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "temperature": 0, "seed": 42, "reasoning_effort": "off",
                "max_tokens": limit, **extra}
        req = Request(endpoint.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        start = time.monotonic()
        with urlopen(req, timeout=240) as response:
            result = json.load(response)
        elapsed = time.monotonic() - start
        if result["model"] != model:
            raise ValueError(f"expected {model}, received {result['model']}")
        return result, elapsed

    lines = [f"Record {i:03d}: reference {(i * 179 + 417) % 997:03d}." for i in range(240)]
    tool = {"type": "function", "function": {"name": "lookup_order", "description": "Look up an order.",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                           "required": ["order_id"]}}}
    cases = [
        ("arithmetic", "Calculate 47 times 83. Reply with only the integer.", {}, lambda m: m["content"].strip() == "3901"),
        ("strict_json", 'Return only a JSON object, no Markdown. From units 4, 6, and 9 return keys "count" and "sum".',
         {}, lambda m: json.loads(m["content"]) == {"count": 3, "sum": 19}),
        ("sql", "SQLite table sales(team TEXT, amount INT). Return only a SELECT statement giving team and total "
         "amount for teams whose total exceeds 10, ordered by total descending then team ascending. No markdown.",
         {}, lambda m: query_matches(m["content"])),
        ("retrieval", "\n".join(lines) + "\nWhat is the reference for record 131? Reply with only its three digits.",
         {}, lambda m: m["content"].strip() == f"{(131 * 179 + 417) % 997:03d}"),
        ("tool_call", "Use lookup_order for order AB-417.", {"tools": [tool]}, correct_call),
    ]
    quality = {}
    for name, prompt, extra, check in cases:
        result, _ = chat(prompt, 128, **extra)
        choice = result["choices"][0]
        try:
            passed = bool(check(choice["message"]))
        except (ValueError, TypeError, KeyError, AttributeError, sqlite3.Error):
            passed = False
        quality[name] = {"pass": passed, "message": choice["message"],
                         "prompt_tokens": result["usage"]["prompt_tokens"]}
    prompts = {
        "prose": "Explain how a city can reduce summertime heat. Write three detailed paragraphs with concrete examples.",
        "code": "Write a Python function that merges overlapping intervals, then give three tests and explain its time complexity.",
    }
    speed = {}
    for name, prompt in prompts.items():
        chat(prompt, 32)  # Warm the prompt and kernels before measuring decode.
        runs = []
        for _ in range(repeats):
            result, elapsed = chat(prompt, 96)
            tokens = result["usage"]["completion_tokens"]
            runs.append({"tokens": tokens, "elapsed_s": elapsed, "end_to_end_tps": tokens / elapsed,
                         "native_timings": result.get("timings", {})})
        speed[name] = {"runs": runs, "median_end_to_end_tps": statistics.median(r["end_to_end_tps"] for r in runs)}
    return {"model": model, "quality": quality, "speed": speed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", help="defaults to the model advertised by the native server")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    if not args.model:
        with urlopen(args.endpoint.rstrip("/") + "/models", timeout=10) as response:
            models = json.load(response)["data"]
        if len(models) != 1:
            parser.error("specify --model when the server does not advertise exactly one model")
        args.model = models[0]["id"]
    report = evaluate(args.endpoint, args.model, args.repeats)
    print(json.dumps(report, indent=2))
    if not all(case["pass"] for case in report["quality"].values()):
        raise SystemExit(1)
