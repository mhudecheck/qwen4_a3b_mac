"""Recompute the two command replay experiments from published task timings."""

import csv
import math
import random
from pathlib import Path
from statistics import quantiles

from bench import compare, load, metrics


TABLES = Path(__file__).resolve().parents[2] / "docs" / "reference"
STAGES = ("ordinary_first_us", "record_us", "ordinary_warm_us", "replay_us")


def audit(path, counts, reference, release=None):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    pairs = {(int(r["round"]), r["task"]): r for r in rows}
    expected = {(rep, task) for rep in (1, 2) for task in reference}
    if len(rows) != len(expected) or pairs.keys() != expected:
        raise ValueError(f"Expected two complete rounds in {path}")
    for (rep, task), row in pairs.items():
        if row["reply_sha256"] != reference[task]["reply_sha256"]:
            raise ValueError(f"Reply mismatch for {task} in round {rep}")
        if not 0 <= int(row["replays"]) <= int(row[counts]):
            raise ValueError(f"Invalid replay count for {task} in round {rep}")
        if not all(0 <= float(row[key]) < math.inf for key in STAGES):
            raise ValueError(f"Invalid stage timing for {task} in round {rep}")
        row["decoded_tokens"] = reference[task]["decoded_tokens"]
        row["passed"] = reference[task]["passed"]
        for src, dst in (("control", "control"), ("cached", "candidate")):
            row[src + "_ms"] = row[src + "_wall_ms"]
            for suffix in ("_ms", "_gpu_tps"):
                if release and float(row[src + suffix]) != float(release[task][f"{dst}{rep}{suffix}"]):
                    raise ValueError(f"Timing mismatch for {task} in round {rep}")
    total = sum(int(r[counts]) for r in rows)
    warm = sum(int(r["replays"]) for r in rows)
    cold_ms, record_ms, ordinary_ms, replay_ms = (sum(float(r[k]) for r in rows) / 1000 for k in STAGES)
    print(f"{path.stem}  {warm}/{total} replayed, first use {cold_ms:.2f} → {record_ms:.2f} ms, "
          f"warm {ordinary_ms:.2f} → {replay_ms:.2f} ms")
    for arm in ("control", "cached"):
        passed, _, _, _, wall, useful, gpu = metrics(rows, arm)
        print(f"  {arm:7}  {passed}/{len(rows)} passed, {wall:.2f} wall, {useful:.2f} passing, {gpu:.2f} GPU tok/s")

    # Sample tasks, preserving the pairing and both orderings of each task.
    times = [tuple(metrics([pairs[i, task] for i in (1, 2)], arm)[2:4]
                   for arm in ("control", "cached")) for task in reference]
    rng = random.Random(73)
    for index, name in enumerate(("wall", "GPU")):
        def change(sample):
            return 100 * (sum(a[index] for a, b in sample) / sum(b[index] for a, b in sample) - 1)

        samples = [change(rng.choices(times, k=len(times))) for _ in range(10_000)]
        interval = quantiles(samples, n=40)
        print(f"  {name} rate {change(times):+.2f}%  95% interval {interval[0]:+.2f}% to {interval[-1]:+.2f}%")


if __name__ == "__main__":
    baseline = load(TABLES / "experts-717ed57.csv")
    deployed = load(TABLES / "draft-aafb392.csv")
    compare(deployed, baseline)
    audit(TABLES / "draft-replay.csv", "drafts", baseline, deployed)
    audit(TABLES / "rollback-replay.csv", "rollbacks", baseline)
