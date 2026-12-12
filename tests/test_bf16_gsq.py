"""CPU-only checks for BF16, weighted fitting, Q4M5 wire layout and policy."""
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
    from tools import gsq_fwht_quant as lab
    from tools.precision import pack_bf16 as packer


def bf16(x):
    return (x.astype("<f4").view("<u4") >> 16).astype("<u2")


def fp32(raw):
    return (raw.astype("<u4") << 16).view("<f4")


def decode(buf, rows, cols, bits):
    if bits == 2:
        return lab.unpack_q2_g64(buf, rows, cols).weights
    if bits == 3:
        return lab.unpack_q3_g64(buf, rows, cols).weights
    row = np.frombuffer(buf, dtype=np.uint8).reshape(rows, -1)
    meta = row[:, cols//2:].view("<f2").astype(np.float32).reshape(rows, cols//128, 2)
    q = row[:, :cols//2]
    values = np.stack((q & 15, q >> 4), axis=-1).reshape(rows, -1, 128)
    return (values * meta[..., 0, None] + meta[..., 1, None]).reshape(rows, cols)


@unittest.skipUnless(np is not None and shutil.which("clang++"), "requires NumPy and clang++")
class BF16Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.fn = packer.kernel(Path(cls.tmp.name))

    def test_activation_weighting_and_groupwise_rtn_bound(self):
        rng = np.random.default_rng(37)
        raw = bf16(rng.standard_normal((16, 512)) / 4)
        ref = fp32(raw)
        h = np.ones(512)
        h[::17] = 300
        for bits in (2, 3, 4):
            width = 128 if bits == 4 else 64
            weighted = packer.quantize(self.fn, raw, h, bits, False)
            flat = packer.quantize(self.fn, raw, np.ones_like(h), bits, False)
            x = ref.reshape(-1, width)
            b = x.min(1, keepdims=True)
            top = (1 << bits) - 1
            s = ((x.max(1, keepdims=True) - b) / top).astype(np.float16).astype(np.float32)
            q = np.floor(np.clip((x - b) / s, 0, top) + .5)
            rtn = (q * s + b).reshape(ref.shape)
            def loss(y):
                return (((ref - y).astype(float)**2 * h).reshape(-1, width)).sum(1)
            fit = loss(decode(weighted, *ref.shape, bits))
            self.assertTrue(np.all(fit <= loss(rtn) + 1e-10))
            self.assertLess(fit.sum(), loss(decode(flat, *ref.shape, bits)).sum())

    def test_never_accept_invalid_inputs(self):
        raw = np.zeros((4, 128), dtype="<u2")
        for weights in (np.zeros(128), np.full(128, -1.), np.full(128, np.inf), np.ones(64)):
            with self.assertRaises(ValueError):
                packer.quantize(self.fn, raw, weights, 3, False)
        raw[0, 0] = 0x7fc0
        with self.assertRaises(ValueError):
            packer.quantize(self.fn, raw, np.ones(128), 3, False)

    def test_early_precision_requires_joint_evidence(self):
        plan = {5: 2, 11: 2, 20: 4}
        report = dict(layers={"5": "q2", "11": "q2", "20": "q4"}, joint_q2=[5, 11], passed=True,
                      insensitive=[5, 11], rows=256, joint_kl=.003, max_kl=.01)
        packer.policy(plan, report)
        packer.policy({i: 3 for i in range(40)})
        for bad in (None, dict(report, joint_q2=[5]), dict(report, rows=0),
                    dict(report, joint_kl=.1), dict(report, insensitive=[5]), dict(report, passed=False)):
            with self.assertRaises(ValueError):
                packer.policy(plan, bad)
        for layer in range(20, 40):
            with self.assertRaisesRegex(ValueError, "forbidden"):
                packer.policy({layer: 2}, report)

    def test_interleaved_overlay_and_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, output = root/"base", root/"trial"
            depth, experts, hidden, intermediate = geometry = (2, 2, 256, 128)
            shapes = ((experts, 2*intermediate, hidden), (experts, hidden, intermediate))
            offset = 16384
            rows, blobs = [], []
            for i in range(depth):
                for name, shape in zip(packer.layer_names(i), shapes):
                    n = shape[0] * shape[1] * packer.row_bytes(shape[2], 3)
                    rows.append(packer.ENTRY.pack(name.encode(), *shape, 0, 0, 0, offset, n, 6, 3, 0, 0, 0))
                    blobs.append((offset, bytes([32+i]) * n))
                    offset = packer.align(offset+n, 16384)
            with base.open("wb") as f:
                f.write(packer.HEADER.pack(b"Q4M5", 1, 64, len(rows), 256, 64, 16384,
                                           sum((blobs[-1][0], len(blobs[-1][1]))), 3, 0, 0, 0))
                f.write(b"".join(rows))
                for loc, payload in blobs:
                    f.seek(loc)
                    f.write(payload)

            shard = root/"layer0.safetensors"
            sources, metadata, cursor = {}, {}, 0
            for name, shape in zip(packer.layer_names(0), shapes):
                arr = np.zeros(shape, np.float32)
                arr[:] = np.arange(shape[1])[None, :, None]/256 + np.arange(experts)[:, None, None]
                src = sources[name] = bf16(arr)
                metadata[name] = dict(dtype="BF16", shape=shape, data_offsets=[cursor, cursor+src.nbytes])
                cursor += src.nbytes
            header = json.dumps(metadata).encode()
            header += b" " * (-len(header) % 8)
            shard.write_bytes(struct.pack("<Q", len(header)) + header + b"".join(x.tobytes() for x in sources.values()))
            def run():
                packer.pack(base, root, root, {0: 4}, output, 2, geometry=geometry)
            np.savez(root/"0.npz", gate=np.zeros((experts, hidden)), down=np.ones((experts, intermediate)))
            with self.assertRaisesRegex(ValueError, "no calibration"):
                run()
            self.assertFalse(output.exists())
            np.savez(root/"0.npz", gate=np.eye(2, 1) * np.ones((experts, hidden)), down=np.ones((experts, intermediate)))
            run()
            with output.open("rb") as f:
                hdr, entries = packer.read_directory(f)
                self.assertEqual(hdr[8], 3)
                for j, name in enumerate(packer.layer_names(0)):
                    rec = entries[name]
                    self.assertEqual(rec[9], 8)
                    self.assertEqual(rec[7] % 16384, 0)
                    f.seek(rec[7])
                    e, rows, cols = shapes[j]
                    raw = f.read(rec[8])
                    actual = decode(raw, e*rows, cols, 4).reshape(e, rows, cols)
                    expected = fp32(sources[name])
                    if j == 0:
                        expected = expected.reshape(e, 2, intermediate, hidden).transpose(0, 2, 1, 3).reshape(expected.shape)
                    np.testing.assert_array_equal(actual, expected)
                for j, name in enumerate(packer.layer_names(1)):
                    f.seek(entries[name][7])
                    self.assertEqual(f.read(entries[name][8]), blobs[2+j][1])
            with self.assertRaises(ValueError):
                run()
            shard.write_bytes(shard.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "truncated"):
                packer.tensors(shard, dict(zip(packer.layer_names(0), shapes)))
