"""Offline affine G64 lab. Quantizers and decoders return Quantized tuples.
FWHT quantization returns weights in the rotated basis; rotate inputs too.
"""
import argparse
from typing import NamedTuple

import numpy as np


class Quantized(NamedTuple):
    weights: np.ndarray  # decoded float32, [rows, cols]
    scales: np.ndarray   # float16, [rows, cols // 64]
    biases: np.ndarray
    codes: np.ndarray    # uint8, [rows, cols]


def fwht_512_normalized(x):
    x = np.asarray(x)
    if x.shape[-1:] != (512,):
        raise ValueError('expected last dimension 512')
    y = np.array(x, dtype=np.result_type(x.dtype, np.float32), order='C', copy=True)
    for stage in range(9):
        pairs = y.reshape(-1, 2, 1 << stage)
        left = pairs[:, 0].copy()
        pairs[:, 0] += pairs[:, 1]
        pairs[:, 1] = left - pairs[:, 1]
    y *= 512 ** -0.5
    return y


def _shape(w):
    rows, cols = np.shape(w)
    if not cols or cols % 64:
        raise ValueError('expected a multiple of 64 columns')
    return rows, cols


def _decoded(s, b, q):
    rows, groups = s.shape
    values = q.reshape(rows, groups, 64) * s.astype(np.float32)[..., None] + b[..., None]
    return Quantized(values.reshape(q.shape), s, b, q)


def _pack(w, s, b, codes, bits):
    rows, cols = _shape(w)
    groups = cols // 64
    q = np.asarray(codes).reshape(rows, cols)
    if not np.issubdtype(q.dtype, np.integer) or np.any((q < 0) | (q >= 1 << bits)):
        raise ValueError('invalid integer codes')
    meta = np.stack([np.asarray(a).reshape(rows, groups) for a in (s, b)], axis=-1)
    meta = meta.astype('<f2').view(np.uint8)
    # Both 32-weight halves end on byte boundaries, including Q3.
    planes = (q.astype(np.uint8)[..., None] >> np.arange(bits, dtype=np.uint8)) & 1
    stream = np.packbits(planes.reshape(rows, cols * bits), axis=1, bitorder='little')
    if bits == 3:
        return np.concatenate((meta, stream.reshape(rows, groups, 24)), axis=2).tobytes()
    return np.concatenate((stream, meta.reshape(rows, groups * 4)), axis=1).tobytes()


def _unpack(buf, rows, cols, bits):
    if not cols or cols % 64:
        raise ValueError('expected a multiple of 64 columns')
    groups = cols // 64
    raw = np.frombuffer(buf, dtype=np.uint8)
    if bits == 3:
        blocks = raw.reshape(rows, groups, 28)
        meta, stream = blocks[..., :4], blocks[..., 4:].reshape(rows, cols * 3 // 8)
    else:
        data = raw.reshape(rows, groups * 20)
        stream, meta = data[:, :cols // 4], data[:, cols // 4:].reshape(rows, groups, 4)
    params = meta.view('<f2')
    planes = np.unpackbits(stream, axis=1, bitorder='little').reshape(rows, cols, bits)
    codes = planes @ (1 << np.arange(bits, dtype=np.uint8))
    return _decoded(params[..., 0], params[..., 1], codes)


def pack_q3_g64(w_fp32, scales_f16, biases_f16, codes):
    return _pack(w_fp32, scales_f16, biases_f16, codes, 3)


def unpack_q3_g64(buf, rows, cols):
    return _unpack(buf, rows, cols, 3)


def pack_q2_g64(w_fp32, scales_f16, biases_f16, codes):
    return _pack(w_fp32, scales_f16, biases_f16, codes, 2)


def unpack_q2_g64(buf, rows, cols):
    return _unpack(buf, rows, cols, 2)


def _fit(W, bits, clip=False, h=None, iters=0):
    rows, cols = _shape(W)
    if bits not in (2, 3):
        raise ValueError('expected 2 or 3 bits')
    top = (1 << bits) - 1
    w = np.asarray(W, dtype=np.float64).reshape(rows, cols // 64, 64)
    if not np.isfinite(w).all():
        raise ValueError('expected finite weights')
    if h is None:
        h = np.ones(cols)
    h = np.asarray(h, dtype=np.float64).reshape(1, cols // 64, 64)
    if np.any(h < 0) or not np.isfinite(h).all():
        raise ValueError('expected finite nonnegative Hessian')
    mass = h.sum(-1, keepdims=True)
    h = np.divide(h, mass, out=np.full_like(h, 1 / 64), where=mass > 0)
    best = np.full(w.shape[:-1], np.inf)
    s, b = np.zeros_like(best), np.zeros_like(best)
    q = np.zeros_like(w)

    def try_params(scale, bias):
        # Score the stored FP16 parameters, not the ideal regression line.
        a, c = (np.clip(v, -65504, 65504).astype(np.float16).astype(np.float64)
                for v in (scale, bias))
        codes = np.divide(w - c[..., None], a[..., None], out=np.zeros_like(w),
                          where=a[..., None] != 0)
        codes = np.floor(np.clip(codes, 0.0, top) + 0.5)
        loss = (h * (w - (codes * a[..., None] + c[..., None])) ** 2).sum(-1)
        take = loss < best
        best[take], s[take], b[take] = loss[take], a[take], c[take]
        q[take] = codes[take]

    lo, hi = w.min(-1), w.max(-1)
    span = hi - lo
    try_params(span / top, lo)
    if clip:
        radius = np.maximum(abs(lo), abs(hi))
        for ratio in (1., .95, .9, .85, .8, .75, .7):
            try_params(2 * ratio * radius / top, -ratio * radius)
        for left in (0., .04, .08, .12, .16):
            for right in (0., .04, .08, .12, .16):
                if left or right:
                    try_params(span * (1 - left - right) / top, lo + span * left)

    # Alternate weighted affine regression and nearest-code assignment.
    mw = (h * w).sum(-1)
    for _ in range(iters):
        mq = (h * q).sum(-1)
        dq = q - mq[..., None]
        var = (h * dq ** 2).sum(-1)
        cov = (h * dq * (w - mw[..., None])).sum(-1)
        slope = np.divide(cov, var, out=np.zeros_like(var), where=var > 0)
        slope = slope.clip(0, 65504).astype(np.float16).astype(np.float64)
        try_params(slope, mw - slope * mq)
    return _decoded(s.astype(np.float16), b.astype(np.float16),
                    q.reshape(rows, cols).astype(np.uint8))


def quantize_rtn(W, bits):
    return _fit(W, bits)


def quantize_mse_clipped(W, bits):
    return _fit(W, bits, clip=True)


def quantize_gsq_hessian(W, diag_hessian, bits, iters=6):
    return _fit(W, bits, clip=True, h=diag_hessian, iters=iters)


def quantize_fwht_gsq(W, X_calib, bits, iters=6):
    x = fwht_512_normalized(X_calib)
    return quantize_gsq_hessian(fwht_512_normalized(W), (x ** 2).sum(0), bits, iters)


def swiglu_fixture(seed=42):
    rng = np.random.default_rng(seed)
    gate, up = rng.standard_normal((2, 128, 512))
    x = gate / (1 + np.exp(-gate)) * up
    # Rare large responses in a small subset of intermediate channels.
    x[np.arange(8) * 13, np.arange(8)] += 20
    w = rng.standard_normal((256, 512)) / np.sqrt(512)
    return x.astype(np.float32), w.astype(np.float32)


def benchmark():
    x, w = swiglu_fixture()
    target = x @ w.T
    rotated = fwht_512_normalized(x)
    print(f'Format  Method                    Relative MSE   Cosine')
    for bits in (2, 3):
        for name, inputs, result in (
            ('RTN', x, quantize_rtn(w, bits)),
            ('MSE-Clipped', x, quantize_mse_clipped(w, bits)),
            ('Hessian-GSQ', x, quantize_gsq_hessian(w, (x ** 2).sum(0), bits)),
            ('FWHT-512 + Hessian-GSQ', rotated, quantize_fwht_gsq(w, x, bits)),
        ):
            y = inputs @ result.weights.T
            rel = np.sum((target - y) ** 2) / np.sum(target ** 2)
            cos = np.sum(target * y) / (np.linalg.norm(target) * np.linalg.norm(y))
            print(f'Q{bits}_G64  {name:24} {rel:12.6f} {cos:9.6f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', action='store_true')
    if parser.parse_args().benchmark:
        benchmark()
    else:
        parser.print_help()
