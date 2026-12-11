#!/usr/bin/env python3
"""Export the checkpoint's Engram key and value projections for local Core ML inference."""
import argparse
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import numpy as np

from profile_ane_projection import read_projection


def export(weights, output):
    prefix = b"model.language_model.layers.1.ple."
    key, key_hash = read_projection(weights, prefix + b"key_proj.weight", (8192, 2048))
    value, value_hash = read_projection(weights, prefix + b"value_proj.weight", (2048, 2048))
    packed = np.concatenate([key, value])[:, :, None, None]

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 2048, 1, 32), dtype=types.fp16)],
                opset_version=ct.target.macOS15)
    def program(embedding):
        return mb.conv(x=embedding, weight=packed, name="projections")

    model = ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                       compute_units=ct.ComputeUnit.CPU_AND_NE, compute_precision=ct.precision.FLOAT16,
                       skip_model_load=True)
    model.user_defined_metadata["qwen4.ple.key.sha256"] = key_hash
    model.user_defined_metadata["qwen4.ple.value.sha256"] = value_hash
    model.save(str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".mlpackage":
        parser.error("--output must be a new .mlpackage path")
    export(args.weights, args.output)
