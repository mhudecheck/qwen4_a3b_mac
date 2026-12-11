#!/usr/bin/env python3
"""Export the loaded DFlash2 checkpoint's context projection to a Core ML package."""
import argparse
import hashlib
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import numpy as np

from pack_qwen4 import ENTRY, HEADER, read_exact
from profile_ane_projection import read_projection


def tensors(path):
    with path.open("rb") as f:
        header = HEADER.unpack(read_exact(f, HEADER.size))
        f.seek(header[5])
        entries = {}
        for _ in range(header[3]):
            entry = ENTRY.unpack(read_exact(f, ENTRY.size))
            entries[entry[0].split(b"\0", 1)[0].decode()] = entry

        def read(name, shape):
            entry = entries[name]
            if entry[10] != len(shape) or entry[1:1 + len(shape)] != shape:
                raise ValueError(f"Unexpected shape for {name}")
            if len(shape) == 2 and entry[9] == 7:
                return read_projection(path, name.encode(), shape)
            if entry[9] != 1 or entry[8] != 2 * np.prod(shape):
                raise ValueError(f"Expected FP16 or Q4_G64 for {name}")
            f.seek(entry[7])
            raw = read_exact(f, entry[8])
            return np.frombuffer(raw, dtype="<f2").reshape(shape), hashlib.sha256(raw).hexdigest()

        names_shapes = [("fc.weight", (2048, 10240)), ("hidden_norm.weight", (2048,))]
        names_shapes += [(f"layers.{layer}.self_attn.{kind}_proj.weight", (256, 2048))
                         for layer in range(5) for kind in ("k", "v")]
        return [read(name, shape) for name, shape in names_shapes]


def export(weights, output):
    values, hashes = zip(*tensors(weights))
    fc = values[0][:, :, None, None]
    norm = values[1][None, :, None, None]
    kv = np.concatenate(values[2:])[:, :, None, None]

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 10240, 1, 32), dtype=types.fp16)],
                opset_version=ct.target.macOS15)
    def program(taps):
        hidden = mb.conv(x=taps, weight=fc)
        mean = mb.reduce_mean(x=mb.square(x=hidden), axes=[1], keep_dims=True)
        scale = mb.rsqrt(x=mb.add(x=mean, y=np.float16(1e-6)))
        normalized = mb.mul(x=mb.mul(x=hidden, y=scale), y=norm)
        return mb.conv(x=normalized, weight=kv, name="context")

    model = ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                       compute_units=ct.ComputeUnit.CPU_AND_NE, compute_precision=ct.precision.FLOAT16,
                       skip_model_load=True)
    model.user_defined_metadata["qwen4.dflash2.context.sha256"] = ",".join(hashes)
    model.save(str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".mlpackage":
        parser.error("--output must be a new .mlpackage path")
    export(args.weights, args.output)
