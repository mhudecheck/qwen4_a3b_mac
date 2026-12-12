#!/usr/bin/env python3
"""Fit DFlash2 on captured native rows with NumPy. No generation or GPU access."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from collect import corpus
from records import Checkpoint, dataset, G, H, R, V
from pack_draft_screen import decode_rows


def batches(rows, size=192):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def half(x):
    return x.astype(np.float16).astype(np.float32)


def log_probs(x):
    centered = x - x.max(1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(1, keepdims=True))


def normalize(x, norm):
    scale = 1 / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-6)
    return x * scale * norm, scale


def replay(data, rows, unary, query, pred, succ, threshold, report_forks=False):
    # Follow the draft's own path even past the first rejected token. The
    # verifier still pays for proposed rows after a miss.
    step = data["step"][rows]
    start = np.flatnonzero(step == 0)
    width = np.diff(np.r_[start, len(rows)])
    prev = data["prev"][rows[start]].copy()
    prob = np.ones(len(start), np.float64)
    hits = np.zeros(len(start), np.int32)
    gated = reachable = first = second = 0
    for j in range(7):
        idx = np.flatnonzero(width > j)
        r = start[idx] + j
        ids = data["ids"][rows[r]]
        scores = unary[r, :16] + np.einsum("bcr,br->bc", succ[ids], pred[prev[idx]] * query[r])
        prev[idx] = ids[np.arange(len(r)), scores.argmax(1)]
        probs = np.exp(log_probs(scores.astype(np.float64)))
        prob[idx] *= probs.max(axis=1)
        cut = prob[idx] < threshold
        if j:
            width[idx[cut]] = j
        if report_forks and 1 <= j <= 4:
            # Decide before seeing the teacher. A rejected trunk still pays
            # for the fork but cannot use either of its continuations.
            top = np.argsort(-probs, axis=1, kind="stable")[:, :2]
            p = np.take_along_axis(probs, top, axis=1)
            gate = cut & (p[:, 0] < 0.65) & (p.sum(1) > 0.85)
            usable = gate & (hits[idx] == j)
            pair = np.take_along_axis(ids, top, axis=1)
            gold = data["gold"][rows[r]]
            gated += gate.sum()
            reachable += usable.sum()
            first += (usable & (pair[:, 0] == gold)).sum()
            second += (usable & (pair[:, 1] == gold)).sum()
        hits[idx] += (hits[idx] == j) & (prev[idx] == data["gold"][rows[r]])
    if report_forks:
        print(f"gate={gated} reachable={reachable} first={first} second={second}")
    return np.minimum(hits, width), width


class Fit:
    def __init__(self, data, codes, draft, target):
        self.d, self.codes = data, codes
        self.norm = draft.read("norm.weight", (H,)).astype(np.float32)
        self.base = draft.read("layers.4.mlp_conv.base_kernel", (2, 2, H))[1].astype(np.float32)
        down = draft.read("layers.4.mlp.down_proj.weight", (H, G * 64), True)
        self.bias = down[:, G * 32:].view("<f2").reshape(H, G, 2)[:, :, 1].astype(np.float32)
        self.project = draft.read("candidate_selector.hidden_projection.weight", (R, H)).astype(np.float32)

        def lookup(name):
            table = draft.read(f"candidate_selector.{name}_codebook", (V, R))
            return np.pad(table[codes[:-1]].astype(np.float32), ((0, 1), (0, 0)))

        self.pred, self.succ = lookup("predecessor"), lookup("successor")
        head = target.read("lm_head.weight", (V, H), True)
        with draft.path.open("rb") as source:
            self.binding = {"draft_sha256": np.frombuffer(hashlib.file_digest(source, "sha256").digest(), "u1"),
                            "head_sha256": np.frombuffer(hashlib.sha256(head).digest(), "u1")}
        self.lm = np.zeros((len(codes), H), np.float32)
        for rows in batches(np.arange(len(codes) - 1), 1024):
            self.lm[rows] = decode_rows(head[codes[rows]])

        # Distill a conditional distribution over the original shortlist
        # plus the target's correction if absent. Never add it during replay.
        gold = data["gold"]
        self.ids = np.column_stack((data["ids"], gold))
        self.duplicate = (data["ids"] == gold[:, None]).any(axis=1)
        self.logp = np.zeros(self.ids.shape, np.float32)
        self.unary = np.column_stack((data["unary"], np.zeros(len(gold), np.float32)))
        valid = np.flatnonzero(data["causal"])
        mismatch = 0
        for rows in batches(valid):
            lm = self.lm[self.ids[rows]]
            scores = np.einsum("bch,bh->bc", lm, data["target"][rows])
            scores[self.duplicate[rows], -1] = -1e9
            mismatch += np.sum(self.ids[rows, scores.argmax(1)] != gold[rows])
            self.logp[rows] = log_probs(scores)
            z, _ = normalize(data["hidden"][rows], self.norm)
            self.unary[rows, -1] = np.einsum("bh,bh->b", lm[:, -1], z)
        print(f"causal={len(valid)} teacher_top1_disagreements={mismatch} vocab_rows={len(codes)-1}")
        if mismatch > 0.001 * len(valid):
            raise ValueError("Teacher reconstruction mismatch")

    def predict(self, rows, weights, backward=False):
        d = self.d
        pred, succ, project, delta = weights
        ids, prev = self.ids[rows], d["prev"][rows]
        x, y = d["cur"][rows], d["lag"][rows]
        dyn = d["dyn"][rows].reshape(-1, 2, H // 16)
        c0 = self.base[0] + dyn[:, 0].repeat(16, axis=1)
        c1 = self.base[1] + dyn[:, 1].repeat(16, axis=1)
        old = d["hidden"][rows]
        new = old + (x @ delta.T) * c0 + (y @ delta.T) * c1
        z, scale = normalize(new, self.norm)
        diff = z - normalize(old, self.norm)[0]
        query = d["query"][rows] + diff @ self.project.T + z @ (project - self.project).T
        lm, p, s = self.lm[ids], pred[prev], succ[ids]
        unary = self.unary[rows] + np.einsum("bch,bh->bc", lm, diff)
        scores = unary + np.einsum("bcr,br->bc", s, p * query)
        scores[self.duplicate[rows], -1] = -1e9
        if not backward:
            return scores, unary, query

        # d KL(teacher || student) / d student logits.
        g = (np.exp(log_probs(scores)) - np.exp(self.logp[rows])) / len(rows)
        edge = np.einsum("bc,bcr->br", g, s)
        dq = edge * p
        dz = np.einsum("bc,bch->bh", g, lm) + dq @ project
        dx = (dz * self.norm - new * scale * (z * dz).mean(1, keepdims=True)) * scale
        grad = (dx * c0).T @ x + (dx * c1).T @ y
        return edge * query, g[:, :, None] * (p * query)[:, None, :], dq.T @ z, grad

    def evaluate(self, rows, weights, threshold, report_forks=False):
        pieces = [self.predict(batch, weights) for batch in batches(rows)]
        scores, unary, query = map(np.concatenate, zip(*pieces))
        mask = self.d["causal"][rows]
        logp = self.logp[rows[mask]]
        kl = (np.exp(logp) * (logp - log_probs(scores[mask]))).sum(1).mean()
        accepted, width = replay(self.d, rows, unary, query, *weights[:2], threshold, report_forks)
        print(f"KL={kl:.6f} cycles={len(width)} accepted={accepted.sum()} proposed={width.sum()} "
              f"mean_emit={1 + accepted.mean():.4f}", flush=True)
        return accepted, width, kl


class Adam:
    """Adam with local clocks for codebook rows. Untouched rows remain exact."""

    def __init__(self, value, rate):
        self.x, self.rate = value, rate
        self.m = np.zeros_like(value)
        self.v = np.zeros_like(value)
        self.t = np.zeros((len(value), 1), np.int32)

    def step(self, grad, ids=None):
        if ids is None:
            rows = slice(None)
        else:
            rows, inverse = np.unique(ids.ravel(), return_inverse=True)
            reduced = np.zeros((len(rows), self.x.shape[1]), np.float32)
            np.add.at(reduced, inverse, grad.reshape(-1, self.x.shape[1]))
            grad = reduced
        self.t[rows] += 1
        self.m[rows] = 0.9 * self.m[rows] + 0.1 * grad
        self.v[rows] = 0.999 * self.v[rows] + 0.001 * grad * grad
        t = self.t[rows]
        m = self.m[rows] / (1 - 0.9 ** t).astype(np.float32)
        v = self.v[rows] / (1 - 0.999 ** t).astype(np.float32)
        self.x[rows] -= self.rate * m / (np.sqrt(v) + 1e-8)


def train(fit, widths, accepted, args):
    d = fit.d
    rng = np.random.default_rng(2407)
    pred = Adam(fit.pred.copy(), 0.0004)
    succ = Adam(fit.succ.copy(), 0.0004)
    matrix = Adam(fit.project.copy(), 0.00008)
    # The input factor ties 64 columns in each Q4 group. The update merges
    # exactly into group biases before the final round to the file's FP16.
    left = Adam(np.zeros((H, 8), np.float32), 0.001)
    right = Adam(rng.normal(0, 0.1, (8, G)).astype(np.float32), 0.003)
    train_rows = np.flatnonzero(d["train"] & d["causal"])
    valid_rows = np.flatnonzero(~d["train"])
    print(f"train_rows={len(train_rows)} validation_rows={d['causal'][valid_rows].sum()}")
    weights = pred.x, succ.x, matrix.x, left.x @ right.x
    a, w, _ = fit.evaluate(np.arange(len(d["step"])), weights, args.threshold, report_forks=True)
    if not np.array_equal(a, accepted) or not np.array_equal(w, widths):
        raise ValueError("Native baseline mismatch, check the draft and confidence threshold")
    print("validation baseline", end=" ")
    fit.evaluate(valid_rows, weights, args.threshold, report_forks=True)
    # Optionally sharpen the training teacher only. Validation KL always
    # compares to the original distribution at unit temperature.
    if args.teacher_temperature != 1:
        fit.logp[train_rows] = log_probs(fit.logp[train_rows] / args.teacher_temperature)
    for epoch in range(1, args.epochs + 1):
        for r in batches(rng.permutation(train_rows)):
            weights = pred.x, succ.x, matrix.x, left.x @ right.x
            gp, gs, gm, gb = fit.predict(r, weights, backward=True)
            pred.step(gp, d["prev"][r])
            succ.step(gs, fit.ids[r])
            matrix.step(gm)
            gl, gr = gb @ right.x.T, left.x.T @ gb
            left.step(gl)
            right.step(gr)
        merged = half(fit.bias + left.x @ right.x) - fit.bias
        rounded = half(pred.x), half(succ.x), half(matrix.x), merged
        if not all(np.isfinite(x).all() for x in rounded):
            raise ValueError("Nonfinite parameter")
        print(f"validation epoch={epoch}", end=" ")
        fit.evaluate(valid_rows, rounded, args.threshold)
        deltas = {**fit.binding, "4d": merged, "projection": rounded[2].astype("<f2")}
        for key, new, old in (("pred", rounded[0], fit.pred), ("succ", rounded[1], fit.succ)):
            changed = np.any(new != old, axis=1)
            deltas[key + "_ids"] = fit.codes[changed].astype("<u4")
            deltas[key] = new[changed].astype("<f2")
        with (args.output / f"epoch-{epoch}.npz").open("xb") as out:
            np.savez(out, **deltas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--teacher-temperature", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.45)
    args = parser.parse_args()
    examples = corpus()
    if examples != json.loads((args.directory / "manifest.json").read_text()):
        parser.error("Corpus mismatch")
    if args.epochs < 1 or not 0 < args.threshold <= 1 or not 0.1 <= args.teacher_temperature <= 1:
        parser.error("Invalid epoch count, temperature or confidence")
    args.output.mkdir(mode=0o700)
    data, codes, widths, accepted = dataset(args.directory, examples)
    fit = Fit(data, codes, Checkpoint(args.draft), Checkpoint(args.target))
    train(fit, widths, accepted, args)
