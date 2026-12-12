"""Check speculative phase accounting and summarize complete timing captures."""
import argparse
import math
from pathlib import Path

from bench import load, PHASES, TRACE_FIELDS


def aggregate(rows):
    totals = dict.fromkeys((*TRACE_FIELDS, "release_ms", "decoded_tokens"), 0.)
    for name, row in rows.items():
        if int(row["cycles"]) != int(row["timed_cycles"]) or int(row["draft_batches"]) > int(row["cycles"]):
            raise ValueError(f"{name} requires complete parallel verifier cycles")
        if int(row["proposed"]) < int(row["accepted"]) or int(row["cycles"]) <= 0:
            raise ValueError(f"invalid acceptance counts for {name}")
        sample = {key: float(row[key]) for key in totals}
        if not all(math.isfinite(value) for value in sample.values()):
            raise ValueError(f"nonfinite timing for {name}")
        if sample["ane_exposed_ms"] > min(sample["ane_call_ms"], sample["target_resume_ms"]) + .02:
            raise ValueError(f"ANE overlap exceeds the observation window for {name}")
        total_gpu = sum(sample[p + "_gpu_ms"] for p in PHASES)
        rate = float(row["release_gpu_tps"])
        if rate <= .01 or abs(total_gpu - 1000*sample["decoded_tokens"]/rate) > .03 + total_gpu*.0051/rate:
            raise ValueError(f"GPU phases differ from the native rate for {name}")
        summed = sample["selector_ms"] + sum(
            sample[p + "_" + k + "_ms"] for p in PHASES for k in ("setup", "queue", "resume", "gpu"))
        # Roundoff across thirteen fields and the final diagnostic clock read.
        if abs(summed - sample["release_ms"]) > .09 + .001 * sample["cycles"]:
            raise ValueError(f"{name} has incomplete timing coverage ({summed} vs {sample['release_ms']})")
        for key in totals:
            totals[key] += sample[key]
    return totals


def report(path, data):
    print(path.name)
    cycles = data["cycles"]
    print(f"{cycles:.0f} cycles, {data['decoded_tokens']/cycles:.4f} tokens/cycle, "
          f"{data['accepted']:.0f}/{data['proposed']:.0f} accepted ({100*data['accepted']/data['proposed']:.2f}%)")
    print("seconds      setup   queue    resume   GPU    batches")
    gpu = 0.
    for phase in PHASES:
        values = [data[f"{phase}_{k}_ms"]/1000 for k in ("setup", "queue", "resume", "gpu")]
        print(f"{phase:10}" + ''.join(f"{value:8.3f}" for value in values) + f"{data[phase + '_batches']:8.0f}")
        gpu += values[-1]
    print(f"Selector {data['selector_ms']/1000:.4f} s, total outside GPU {data['release_ms']/1000-gpu:.4f} s")
    print(f"Within target setup, slots {data['slot_ms']/1000:.4f} s. "
          f"ANE calls {data['ane_call_ms']/1000:.4f} s, exposed after feedback {data['ane_exposed_ms']:.2f} ms.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+")
    for path in parser.parse_args().csv:
        report(path, aggregate(load(path)))
