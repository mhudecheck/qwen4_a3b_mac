"""Precision floor for direct BF16 packing and deployable layer plans."""
import math

TAPS = frozenset((20, 24, 28, 32, 36))  # Zero-based engine_pipelines.hpp indices


def policy(layers, verification=None):
    if not layers or any(type(i) is not int or not 0 <= i < 40 or bits not in (2, 3, 4) for i, bits in layers.items()):
        raise ValueError("expected unique layers 0..39 and q2, q3 or q4")
    q2 = sorted(i for i, bits in layers.items() if bits == 2)
    if not q2:
        return
    if q2[-1] >= 20 or TAPS.intersection(q2):
        raise ValueError("Q2 forbidden on layers 20..39 and DFlash2 taps")
    # The complete set must have passed a simultaneous ablation. Individual
    # layer rankings alone cannot authorize a lower precision combination.
    report = verification or {}
    plan = {str(i): f"q{bits}" for i, bits in layers.items()}
    if (report.get("layers") != plan or report.get("joint_q2") != q2 or report.get("passed") is not True
            or report.get("insensitive") != q2 or type(report.get("rows")) is not int or report["rows"] <= 0
            or not 0 <= report.get("joint_kl", -1) <= report.get("max_kl", -1) < math.inf):
        raise ValueError("expected matching joint Q2 verification and per-layer insensitivity evidence")
