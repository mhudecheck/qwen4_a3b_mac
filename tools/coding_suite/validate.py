"""Evaluate the fixed coding fixtures without loading model weights. Requires macOS."""

import argparse
import json
import random
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from catalog import TASKS
from extra_cases import expanded

CHECK_JS = Path(__file__).resolve().parents[2] / "build" / "coding-check-js"
LANG = {"python": "python", "javascript": "javascript", "sqlite": "sql"}


def source(task, answer):
    fences = re.findall(r"^```([^\n]*)\n(.*?)\n```[ \t]*$", answer, re.S | re.M)
    tags = {
        "python": {"", "py", "python"},
        "javascript": {"", "js", "javascript"},
        "sqlite": {"", "sqlite", "sql"},
    }
    if len(fences) == 1 and fences[0][0].strip().lower() in tags[task["language"]]:
        return fences[0][1].strip()
    if not fences and "```" not in answer:
        return answer.strip()
    return None


PY_CHILD = r"""
import array, bisect, calendar, collections, contextlib, copy, ctypes, decimal, fractions, functools, heapq, itertools, json, math, operator, re, resource, statistics, string, struct, sys, typing
code,name,cases=json.load(sys.stdin)
resource.setrlimit(resource.RLIMIT_CPU,(2,2))
sandbox=ctypes.CDLL('/usr/lib/libsandbox.dylib')
err=ctypes.c_char_p()
if sandbox.sandbox_init(b'(version 1)(deny default)(allow signal (target self))',0,ctypes.byref(err)):sys.exit(70)
ns={}
with contextlib.redirect_stdout(None),contextlib.redirect_stderr(None):
    exec(code,ns)
    fn=ns[name]
    for args,expected in cases:
        before=json.dumps(args,ensure_ascii=True,sort_keys=True)
        got=fn(*args)
        if json.dumps(args,ensure_ascii=True,sort_keys=True)!=before:sys.exit(1)
        if json.dumps(got,allow_nan=False,sort_keys=True)!=json.dumps(expected,allow_nan=False,sort_keys=True):sys.exit(1)
print('PASS')
"""


def function_check(t, code, cases):
    if t["language"] == "python":
        cmd = [sys.executable, "-I", "-S", "-B", "-c", PY_CHILD]
        data = json.dumps([code, t["function"], cases])
    else:
        code = re.sub(r"^\s*export\s+(?:default\s+)?", "", code, flags=re.M)
        cmd = [str(CHECK_JS)]
        data = f"""(()=>{{"use strict";const module={{exports:{{}}}},exports=module.exports;{code}
const checkFunction=typeof {t["function"]}==='function'?{t["function"]}:(typeof module.exports==='function'?module.exports:module.exports['{t["function"]}']);
for(const [a,want] of {json.dumps(cases)}){{
 const before=JSON.stringify(a), got=checkFunction(...a);
 if(JSON.stringify(a)!==before || JSON.stringify(got)!==JSON.stringify(want))return false;
}}
return true;}})()"""
    try:
        r = subprocess.run(
            cmd,
            input=data,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd="/",
            env={"LC_ALL": "C"},
            timeout=5,
        )
    except subprocess.TimeoutExpired:
        return False
    if (t["language"] == "python" and r.returncode == 70) or (
        t["language"] == "javascript" and r.returncode == 2
    ):
        raise RuntimeError("OS sandbox initialization failed")
    return r.returncode == 0 and (t["language"] != "python" or r.stdout == "PASS\n")


def sql_check(t, code):
    rng = random.Random(481)
    allowed = {sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE}
    for table_data, expected in [({}, []), *t["cases"]]:
        for reorder in [False, True]:
            with closing(sqlite3.connect(":memory:")) as db:
                for schema in t["schema"].split("; "):
                    db.execute("CREATE TABLE " + schema)
                for table, rows in table_data.items():
                    rows = list(rows)
                    if reorder:
                        rng.shuffle(rows)
                    if rows:
                        marks = ",".join("?" for _ in rows[0])
                        db.executemany(f"INSERT INTO {table} VALUES({marks})", rows)
                db.commit()
                funcs = {row[0].lower() for row in db.execute("PRAGMA function_list") if row[1]} - {
                    "load_extension",
                    "readfile",
                    "writefile",
                    "random",
                    "randomblob",
                }
                db.execute("PRAGMA query_only=ON")
                db.execute("PRAGMA trusted_schema=OFF")
                db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 100_000)
                db.set_authorizer(
                    lambda op, a, b, *_: (
                        sqlite3.SQLITE_OK
                        if op in allowed or (op == sqlite3.SQLITE_FUNCTION and (b or "").lower() in funcs)
                        else sqlite3.SQLITE_DENY
                    )
                )
                calls = 0

                def limit():
                    nonlocal calls
                    calls += 1
                    return calls > 200

                db.set_progress_handler(limit, 100)
                try:
                    got = [list(row) for row in db.execute(code).fetchmany(len(expected) + 1)]
                except (sqlite3.Error, OverflowError, ValueError):
                    return False
                if got != expected:
                    return False
    return True


def check(task_id, answer, finish="stop"):
    if finish != "stop" or not isinstance(answer, str) or len(answer) > 65536:
        return False
    t = TASKS[task_id]
    code = source(t, answer)
    if not code:
        return False
    if t["language"] == "sqlite":
        return sql_check(t, code)
    return function_check(t, code, [*t["cases"], *expanded(t)])


def manifest():
    return [{k: t[k] for k in ("id", "language", "family", "split", "prompt")} for t in TASKS.values()]


def main():
    if sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11 or newer for SQLite resource limits.")
    p = argparse.ArgumentParser()
    a = p.add_mutually_exclusive_group(required=True)
    a.add_argument("--manifest", action="store_true")
    a.add_argument("--self-test", action="store_true")
    a.add_argument("--answers", type=Path, help="JSONL of {id,answer,finish}; finish must be stop")
    args = p.parse_args()
    if args.manifest:
        for row in manifest():
            print(json.dumps(row, ensure_ascii=False))
        return
    if args.answers:
        seen = set()
        for line in args.answers.read_text().splitlines():
            row = json.loads(line)
            name = row["id"]
            if name in seen or name not in TASKS:
                raise ValueError("unknown or duplicate id: " + name)
            seen.add(name)
            print(
                json.dumps(
                    {
                        "id": name,
                        "split": TASKS[name]["split"],
                        "passed": check(name, row.get("answer"), row.get("finish")),
                    }
                )
            )
        if seen != set(TASKS):
            raise ValueError(f"Missing answers for {sorted(set(TASKS) - seen)}")
        return
    fam = {
        part: {(t["language"], t["family"]) for t in TASKS.values() if t["split"] == part}
        for part in ["train", "holdout"]
    }
    if fam["train"] & fam["holdout"]:
        raise ValueError("Overlapping training and held-out families")
    failed = []
    for name, t in TASKS.items():
        tag = LANG[t["language"]]
        ref = t["reference"]
        marked = f"```{tag}\n{ref}\n```"
        neutral = {
            "python": f"def {t['function']}(*args): return None",
            "javascript": f"function {t['function']}(){{return null}}",
            "sqlite": "SELECT 1 WHERE 0",
        }[t["language"]]
        if not check(name, marked) or check(name, neutral) or check(name, marked, "length"):
            failed.append(name)
    mutants = {
        "balanced_indices": "def balanced_indices(xs):return [i for i in range(len(xs)) if sum(xs[:i+1])==sum(xs[i+1:])]",
        "merge_streams": "def first_scores(streams,k):return sorted(set(x for a in streams for x in a))[:k]",
        "server_assignment": "def assign_servers(jobs,k):return [i%k for i in range(len(jobs))]",
        "little_words": "def unpack_words(data):return [(data[i]<<8)+data[i+1] for i in range(0,len(data)-1,2)]",
        "ratio_normalize": "def simplify_ratio(a,b):\n import math\n g=math.gcd(a,b);return [a//g,b//g]",
        "ring_steps": "function ringSteps(n,a,b){return (b-a+n)%n}",
        "decimal_spans": "function decimalSpans(s){return [...s.matchAll(/[0-9]+/g)].map(m=>[m.index,m.index+m[0].length,String(Number(m[0]))])}",
        "polygon_area": "function polygonArea(p){let s=0;for(let i=0;i<p.length;i++){let a=p[i],b=p[(i+1)%p.length];s+=a[0]*b[1]-a[1]*b[0];}return s/2;}",
        "current_status": "SELECT account,state FROM status_log GROUP BY account HAVING MAX(tick) ORDER BY account",
        "spread_by_line": "SELECT line,MAX(v)-MIN(v) FROM samples GROUP BY line HAVING COUNT(DISTINCT v)>=2 ORDER BY line",
        "required_skills": "SELECT DISTINCT p.name FROM people p JOIN skills s ON p.name=s.name JOIN required r ON r.skill=s.skill ORDER BY p.name",
        "ancestor_depth": "DELETE FROM staff RETURNING id,0",
    }
    failed.extend(name for name, wrong in mutants.items() if check(name, wrong))
    if failed:
        raise SystemExit("Failed: " + ", ".join(failed))
    print(
        f"Passed {len(TASKS)} references and rejected {len(TASKS)} constant, {len(mutants)} incorrect and {len(TASKS)} incomplete answers. Training families {len(fam['train'])}, held out {len(fam['holdout'])}."
    )


if __name__ == "__main__":
    main()
