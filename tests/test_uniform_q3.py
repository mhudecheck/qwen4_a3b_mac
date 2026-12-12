"""All-layer Q3 packing keeps every byte outside the selected tensors."""
import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from tools.precision import pack_bf16 as packer
    from tools.precision import uniform_q3 as uniform


@unittest.skipUnless(np is not None and shutil.which("clang++"), "requires NumPy and clang++")
class UniformPacking(unittest.TestCase):
    def test_all_layers_and_missing_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, output = root / "base", root / "out"
            geometry = (2, 2, 128, 64)
            records, offset = [], 16384
            original = {}
            rng = np.random.default_rng(4)
            for layer in range(2):
                data, header = bytearray(), {}
                for name, shape in zip(packer.layer_names(layer), ((2, 128, 128), (2, 128, 64))):
                    x = (rng.normal(size=shape).astype("<f4").view("<u4") >> 16).astype("<u2")
                    original[name] = x
                    header[name] = dict(dtype="BF16", shape=shape, data_offsets=[len(data), len(data)+x.nbytes])
                    data.extend(x.tobytes())
                    count = 2 * shape[1] * packer.row_bytes(shape[2], 3)
                    records.append(packer.ENTRY.pack(name.encode(), *shape, 0, 0, 0, offset, count, 6, 3, 0, 0, 0))
                    offset = packer.align(offset + count, 16384)
                blob = json.dumps(header).encode()
                blob += b" " * (-len(blob) % 8)
                (root / f"layer{layer}.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob + data)
                np.savez(root / f"{layer}.npz", gate=np.ones((2, 128)), down=np.ones((2, 64)))
            prefix = packer.HEADER.pack(b"Q4M5", 1, 64, len(records), 256, 64, 16384, offset, 3, 0, 0, 0)
            base.write_bytes((prefix + b"".join(records)).ljust(offset, b"Z"))

            def pack():
                uniform.uniform(base, root, root, output, 2, geometry=geometry)

            pack()
            with base.open("rb") as src, output.open("rb") as dst:
                hdr, entries = packer.read_directory(src)
                self.assertEqual(packer.read_directory(dst), (hdr, entries))
                uniform.preserve(src, dst, uniform.remaining_ranges(entries, original, offset), verify=True)
                fn = packer.kernel(root, scalar=True)
                for name, raw in original.items():
                    expected = b"".join(packer.quantize(fn, x, np.ones(x.shape[1]), 3,
                                                        "gate_up" in name).tobytes() for x in raw)
                    dst.seek(entries[name][7])
                    self.assertEqual(dst.read(entries[name][8]), expected)
            with self.assertRaises(ValueError):
                pack()
            output.unlink()
            (root / "layer1.safetensors").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "missing BF16"):
                pack()
            self.assertFalse(output.exists())
