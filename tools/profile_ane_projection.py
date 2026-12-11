#!/usr/bin/env python3
"""Profile one packed DeltaNet projection at native verifier widths using local Core ML."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan
import numpy as np

from pack_qwen4 import ENTRY, HEADER


def read_projection(path, key, shape):
    with path.open("rb") as f:
        header = HEADER.unpack(f.read(HEADER.size))
        f.seek(header[5])
        for _ in range(header[3]):
            entry = ENTRY.unpack(f.read(ENTRY.size))
            if entry[0].split(b"\0", 1)[0] == key:
                break
        else:
            raise ValueError(f"missing projection {key!r}")
        n, k = entry[1:3]
        if (n, k) != shape or (entry[9], entry[10]) != (7, 2) or entry[8] != n * (k // 64) * 36:
            raise ValueError(f"expected a {shape} Q4_G64 projection for {key!r}")
        f.seek(entry[7])
        raw = np.frombuffer(f.read(entry[8]), dtype="u1").reshape(n, -1)
    packed = raw[:, :k // 2]
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(n, -1, 64)
    affine = raw[:, k // 2:].copy().view("<f2").reshape(n, -1, 2).astype("f4")
    weights = (codes * affine[:, :, 0:1] + affine[:, :, 1:2]).astype("f2").reshape(n, k)
    return weights, hashlib.sha256(raw).hexdigest()


def profile(weights, rows):
    n, k = weights.shape

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, k, 1, rows), dtype=types.fp16)],
                opset_version=ct.target.macOS15)
    def program(x):
        return mb.conv(x=x, weight=weights[:, :, None, None])

    units = ct.ComputeUnit.CPU_AND_NE
    model = ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                       compute_units=units, compute_precision=ct.precision.FLOAT16)
    plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), compute_units=units)
    operations = {}
    for op in plan.model_structure.program.functions["main"].block.operations:
        if op.operator_name != "const":
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            operations[op.operator_name] = type(usage.preferred_compute_device).__name__ if usage else None
    rng = np.random.default_rng(33)
    weights_fp32 = weights.astype("f4")
    times, errors = [], []
    for _ in range(25):
        x = rng.normal(0, 0.1, (1, k, 1, rows)).astype("f2")
        start = time.perf_counter_ns()
        y = next(iter(model.predict({"x": x}).values()))
        times.append((time.perf_counter_ns() - start) / 1e6)
        expected = weights_fp32 @ x.reshape(k, rows).astype("f4")
        errors.append(float(np.max(np.abs(expected - y.reshape(n, rows)))))
    return {"rows": rows, "preferred_device": operations, "median_predict_ms": median(times[5:]),
            "max_abs_error_against_fp32": max(errors)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[1] /
                        "models/qwen4_a3b_hybrid_q3e.q4m5")
    parser.add_argument("--rows", type=int, nargs="+", default=[4, 8, 16, 32])
    args = parser.parse_args()
    if not all(1 <= rows <= 512 for rows in args.rows):
        parser.error("use between 1 and 512 rows")
    weights, _ = read_projection(args.weights, b"model.language_model.layers.0.linear_attn.in_proj_z.weight",
                                 (4096, 2048))
    print(json.dumps([profile(weights, rows) for rows in args.rows], indent=2))
