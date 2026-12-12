#!/usr/bin/env python3
"""Fit a single recurrent layer on native draft windows. Replay is greedy and self-fed."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

from collect import corpus
from fit import Adam, batches, log_probs
from records import Checkpoint, H, R, V, cycles
from pack_draft_screen import decode_rows

D, K, TOP = 32, 7, 16
NAMES = ("token", "query", "recur", "output")
MAGIC = b"Q4MICR1\0"


def init(rng):
    # A zero output starts exactly at the deployed bilinear selector.
    return dict(token=rng.normal(0, .022, (R, D)).astype("f4"),
                query=rng.normal(0, .022, (R, D)).astype("f4"),
                recur=rng.normal(0, .10, (D, D)).astype("f4"),
                output=np.zeros((D, R), "f4"))


def step(weights, p, q, prev_state):
    state = np.tanh((8 * p) @ weights["token"] + (q / 16) @ weights["query"]
                    + prev_state @ weights["recur"])
    return p * q + state @ weights["output"], state


def objective(weights, p, q, succ, unary, teacher, mask):
    """Teacher-force true prefixes and differentiate through the complete history."""
    states = [np.zeros((len(p), D), p.dtype)]
    logp = np.empty_like(unary)
    for j in range(K):
        mix, h = step(weights, p[:, j], q[:, j], states[-1])
        scores = unary[:, j] + np.einsum("bcr,br->bc", succ[:, j], mix)
        logp[:, j] = log_probs(scores)
        states.append(h)
    scale = mask / max(1, int(mask.sum()))
    loss = -np.sum((teacher * logp).sum(-1) * scale)
    grad = (np.exp(logp) - teacher) * scale[..., None]
    gm = np.einsum("btc,btcr->btr", grad, succ)
    g = {name: np.zeros_like(x) for name, x in weights.items()}
    carry = np.zeros_like(states[0])
    for j in reversed(range(K)):
        h = states[j + 1]
        g["output"] += h.T @ gm[:, j]
        dz = (carry + gm[:, j] @ weights["output"].T) * (1 - h * h)
        g["token"] += (8 * p[:, j]).T @ dz
        g["query"] += (q[:, j] / 16).T @ dz
        g["recur"] += states[j].T @ dz
        carry = dz @ weights["recur"].T
    return loss, g


def greedy(weights, pred, succ, anchor, query, ids, unary, lengths, threshold=.45):
    """The only label input is the known anchor. Return the complete draft and confidence cut."""
    n = len(anchor)
    state = np.zeros((n, D), np.float32)
    previous = anchor
    path = np.empty((n, K), np.int32)
    width = lengths.copy()
    confidence = np.ones(n, np.float64)
    for j in range(K):
        mix, state = step(weights, pred[previous], query[:, j], state)
        scores = unary[:, j] + np.einsum("bcr,br->bc", succ[ids[:, j]], mix)
        previous = ids[np.arange(n), j, scores.argmax(1)]
        path[:, j] = previous
        confidence *= np.exp(log_probs(scores.astype("f8")).max(1))
        if j:
            width[(width > j) & (confidence < threshold)] = j
    return path, width


def load(root, examples, draft, target):
    windows = []
    for i, ex in enumerate(examples):
        truths = {}
        start = len(windows)
        for pos, anchor, labels, width, row in cycles(root / f"{i}.bin"):
            for j, value in enumerate([anchor, *labels], pos):
                if truths.setdefault(j, value) != value:
                    raise ValueError("Inconsistent teacher prefix")
            windows.append(dict(pos=pos, anchor=anchor, k=len(row["ids"]), width=width - 1, prompt=i,
                                train=ex["split"] == "train", hits=len(labels) - 1,
                                **{key: row[key] for key in ("query", "ids", "unary", "target", "causal")}))
        if start == len(windows):
            raise ValueError("Empty prompt")
        for window in windows[start:]:
            window["gold"] = [truths.get(window["pos"] + j + 1, V) for j in range(K)]
    d = {key: np.array([w[key] for w in windows])
         for key in ("anchor", "k", "width", "hits", "train", "gold", "prompt")}
    for key in ("query", "ids", "unary", "target", "causal"):
        part = windows[0][key]
        padded = np.zeros((len(windows), K) + part.shape[1:], part.dtype)
        for i, w in enumerate(windows):
            padded[i, :w["k"]] = w.pop(key)
        d[key] = padded
    # Only map the codebooks and packed vocabulary rows used by these traces.
    codes = np.unique(np.r_[d["ids"].ravel(), d["anchor"], d["gold"].ravel(), V])
    for key in ("gold", "anchor", "ids"):
        d[key] = np.searchsorted(codes, d[key])
    for key, name in (("pred", "predecessor"), ("succ", "successor")):
        table = draft.read(f"candidate_selector.{name}_codebook", (V, R))
        d[key] = np.pad(table[codes[:-1]].astype("f4"), ((0, 1), (0, 0)))
    d["prev"] = np.column_stack((d["anchor"], d["gold"][:, :-1]))
    # Missing corrections cannot be emitted by a selector. Never add teacher IDs to the shortlist.
    match = d["ids"] == d["gold"][..., None]
    d["fit"] = d["causal"] & match.any(-1) & d["train"][:, None]
    valid = np.where(d["fit"])
    head = target.read("lm_head.weight", (V, H), True)
    d["teacher"] = np.zeros_like(d["unary"])
    target_states = d.pop("target")
    bad = 0
    for batch in batches(np.arange(len(valid[0])), 96):
        rows = tuple(x[batch] for x in valid)
        ids = d["ids"][rows]
        used, indices = np.unique(ids.ravel(), return_inverse=True)
        lm = decode_rows(head[codes[used]])
        scores = np.einsum("bch,bh->bc", lm[indices].reshape(-1, TOP, H), target_states[rows])
        bad += np.sum(ids[np.arange(len(ids)), scores.argmax(1)] != d["gold"][rows])
        d["teacher"][rows] = np.exp(log_probs(scores))
    if bad:
        raise ValueError(f"Teacher disagrees at {bad} reachable positions")
    return d


def evaluate(d, weights, rows, baseline=False):
    path, width = greedy(weights, d["pred"], d["succ"], *(d[name][rows] for name in
                          ("anchor", "query", "ids", "unary", "k")))
    prefix = np.cumprod(path == d["gold"][rows], axis=1).sum(1)
    hits = np.minimum(width, prefix)
    if baseline and (not np.array_equal(hits, d["hits"][rows]) or not np.array_equal(width, d["width"][rows])):
        raise ValueError("Baseline differs from recorded native decisions")
    return hits, width


def export(path, w, digest):
    payload = b"".join(w[name].astype("<f4").tobytes() for name in NAMES)
    if not all(np.isfinite(v).all() for v in w.values()):
        raise ValueError("Nonfinite weights")
    with path.open("xb") as out:
        out.write(struct.pack("<8sII", MAGIC, D, R) + digest + sha256(payload).digest() + payload)


def native_check(executable, model, d, rows, digest, baseline, weights):
    """Transfer compact codebook rows, anchors, candidate IDs, queries and unaries only."""
    window = np.dtype([("anchor", "<u4"), ("k", "<u4"), ("ids", "<u4", (K, TOP)),
                      ("query", "<f4", (K, R)), ("unary", "<f4", (K, TOP))])
    records = np.empty(len(rows), window)
    for key in window.names:
        records[key] = d[key][rows]
    source = digest + struct.pack("<II", len(rows), len(d["pred"]))
    for name in ("pred", "succ"):
        source += d[name].astype("<f2").tobytes()
    result = subprocess.run([executable, model], input=source + records.tobytes(),
                            stdout=subprocess.PIPE, check=True)
    outputs = np.frombuffer(result.stdout, "<u4").reshape(2, len(rows), 1 + K)
    live = np.arange(K) < d["k"][rows, None]
    for native, w in zip(outputs, (baseline, weights)):
        path, width = greedy(w, d["pred"], d["succ"], *(d[name][rows] for name in
                              ("anchor", "query", "ids", "unary", "k")))
        if not np.array_equal(native[:, 0], width) or not np.array_equal(native[:, 1:][live], path[live]):
            raise ValueError(f"Native mismatch: {np.sum(native[:, 0] != width)} cuts, "
                             f"{np.sum(native[:, 1:][live] != path[live])} choices")
    print(f"C++ and NumPy paths agree for both arms on {live.sum()} choices and {len(rows)} cuts")


def epochs(d, train_rows, seed, rate, count):
    rng = np.random.default_rng(seed)
    w = init(rng)
    optim = {name: Adam(v, rate) for name, v in w.items()}
    for epoch in range(1, count + 1):
        for rows in batches(rng.permutation(train_rows), 64):
            _, g = objective(w, d["pred"][d["prev"][rows]], d["query"][rows], d["succ"][d["ids"][rows]],
                             d["unary"][rows], d["teacher"][rows], d["fit"][rows])
            for name, optimizer in optim.items():
                optimizer.step(g[name])
        yield epoch, w


def calibrate(d, seed):
    # Hold back every fourth fitting prompt in each domain. The penalty is
    # a simple width proxy, not a measured per-token GPU cost.
    hold = d["prompt"] % 4 == 3
    fit = np.flatnonzero(d["train"] & ~hold)
    tune = np.flatnonzero(d["train"] & hold)
    choices = []
    for rate in (.00025, .0005, .001, .002):
        for epoch, w in epochs(d, fit, seed, rate, 4):
            h, width = evaluate(d, w, tune)
            choices.append((int(100 * h.sum() - 35 * width.sum()), rate, epoch))
    _, rate, count = max(choices)
    print(f"calibration windows={len(tune)} rate={rate} epochs={count}")
    return rate, count


def train(d, args):
    w = init(np.random.default_rng(args.seed))
    valid = np.flatnonzero(~d["train"])
    train_rows = np.flatnonzero(d["train"])
    evaluate(d, w, np.arange(len(d["train"])), True)
    print(f"fit={d['fit'].sum()} train={len(train_rows)} validation={len(valid)}")
    anchor = d["hits"][valid]
    print(f"baseline hits={anchor.sum()} proposed={d['width'][valid].sum()}")
    with args.draft.open("rb") as stream:
        digest = file_digest(stream, "sha256").digest()
    rate, count = calibrate(d, args.seed) if args.calibrate else (args.rate, args.epochs)
    for epoch, w in epochs(d, train_rows, args.seed, rate, count):
        hits, width = evaluate(d, w, valid)
        print(f"epoch={epoch} hits={hits.sum()} proposed={width.sum()} gains={(hits>anchor).sum()} "
              f"losses={(hits<anchor).sum()} changed_width={(width!=d['width'][valid]).sum()}", flush=True)
        artifact = args.output / f"epoch-{epoch}.q4mh"
        export(artifact, w, digest)
        if epoch == count:
            ablated = dict(w, recur=np.zeros_like(w["recur"]))
            first_order, first_width = evaluate(d, ablated, valid)
            print(f"memory ablated hits={first_order.sum()} proposed={first_width.sum()} "
                  f"prefixes_changed={(first_order != hits).sum()}")
        if args.native and epoch == count:
            native_check(args.native, artifact, d, valid, digest, init(np.random.default_rng(args.seed)), w)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", type=Path, help="CPU replay executable for final epoch parity")
    parser.add_argument("--calibrate", action="store_true", help="Select rate and epoch on fitting prompts only")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2407)
    parser.add_argument("--rate", type=float, default=.001)
    args = parser.parse_args()
    examples = corpus()
    if examples != json.loads((args.directory / "manifest.json").read_text()):
        parser.error("Corpus mismatch")
    if args.epochs < 1 or not 0 < args.rate <= .1:
        parser.error("Invalid epoch count or learning rate")
    args.output.mkdir(mode=0o700)
    train(load(args.directory, examples, Checkpoint(args.draft), Checkpoint(args.target)), args)
