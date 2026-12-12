#!/usr/bin/env python3
"""Qwen4-35B-A3B precision planner. Costs and budgets are bytes.

Sensitivity JSON: {"layers":{"0":{"q2":1,"q3":0.3,"q4":0,
"p_route":0.03,"buckets":[...]}, ...}}. p_route (per-expert activation
probability) and buckets (eight probabilities in expert ID order) are
optional. Without calibration data the CLI uses a synthetic demo profile.
"""
import argparse
import json
import math
if __package__:
    from .precision.policy import policy
else:
    from precision.policy import policy
from pathlib import Path

MIB = 1 << 20
# Q4M5's 971-entry, 16 KiB aligned MLX4 layout. Routed tensors are
# multiples of 16 KiB in all three formats. The CPU embedding is last.
MAPPED_DENSE = 1_340_669_952
CPU_EMBEDDING = 248320 * (2048 // 2 + 2048 // 64 * 4)
DENSE = 1850 * MIB
SIZES = (240 * MIB, 336 * MIB, 408 * MIB)
OPTIONS = ('q2', 'q3', 'q4')


def _check(rows, costs):
    if not rows or len(rows) != len(costs):
        raise ValueError('expected one cost row per group')
    for row, cost in zip(rows, costs):
        if len(row) != 3 or len(cost) != 3 or not all(map(math.isfinite, (*row, *cost))) or min(cost) < 0:
            raise ValueError('expected three finite values and nonnegative costs')


def _softmax(row):
    peak = max(row)
    weights = [math.exp(x - peak) for x in row]
    total = sum(weights)
    return [x / total for x in weights]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _expected(p, values):
    return math.fsum(_dot(a, b) for a, b in zip(p, values))


def retract_to_budget(logits, costs, budget):
    """Return shifted logits on the equality manifold (or slack if B > max)."""
    _check(logits, costs)
    minimum = math.fsum(map(min, costs))
    maximum = math.fsum(map(max, costs))
    if not math.isfinite(budget) or budget < minimum:
        raise ValueError('infeasible budget')
    if minimum == maximum or budget > maximum:
        return [list(row) for row in logits]
    # Remove row constants and scale tau to avoid large common offsets.
    scale = max(max(row) - min(row) for row in costs)
    delta = [[(x - min(row)) / scale for x in row] for row in costs]
    if budget in (minimum, maximum):
        extreme = min if budget == minimum else max
        return [[z if c == extreme(row) else -math.inf for z, c in zip(zs, row)]
                for zs, row in zip(logits, costs)]

    def evaluate(tau):
        shifted = [[z - tau * d for z, d in zip(row, ds)] for row, ds in zip(logits, delta)]
        return shifted, _expected(map(_softmax, shifted), costs)

    lo, hi = -1., 1.
    while evaluate(lo)[1] < budget:
        lo *= 2
    best, value = evaluate(hi)
    while value > budget:
        hi *= 2
        best, value = evaluate(hi)
    for _ in range(80):
        mid = (lo + hi) / 2
        candidate, value = evaluate(mid)
        if value > budget:
            lo = mid
        else:
            hi, best = mid, candidate
            if budget - value <= budget * 1e-10:
                break
    return best


def _gradient(p, values):
    result = []
    for row, v in zip(p, values):
        mean = _dot(row, v)
        result.extend(x * (y - mean) for x, y in zip(row, v))
    return result


def solve_rco_continuous(losses, costs, budget, p_route=None, lambda_mem=1.,
                         lambda_bw=0., steps=60, lr=1., momentum=.85):
    """Return probability rows; budget is in weighted cost units."""
    _check(losses, costs)
    routes = [0.] * len(costs) if p_route is None else p_route
    if len(routes) != len(costs) or not all(0 <= r <= 1 for r in routes):
        raise ValueError('invalid routing probabilities')
    effective = [[c * (lambda_mem + lambda_bw * r) for c in row]
                 for row, r in zip(costs, routes)]
    z = retract_to_budget([[0.] * 3 for _ in costs], effective, budget)
    p = list(map(_softmax, z))
    if any(-math.inf in row for row in z):
        return p
    velocity = [0.] * (3 * len(costs))
    best, score = p, _expected(p, losses)
    for _ in range(steps):
        normal = _gradient(p, effective)
        grad = _gradient(p, losses)
        # Projection is linear: transport the old momentum and project the
        # new gradient together onto the current tangent space.
        velocity = [momentum * v - lr * g for v, g in zip(velocity, grad)]
        norm2 = _dot(normal, normal)
        if norm2 and budget < math.fsum(map(max, effective)):
            factor = _dot(velocity, normal) / norm2
            velocity = [v - factor * n for v, n in zip(velocity, normal)]
        trial = [[x + velocity[3*i+k] for k, x in enumerate(row)] for i, row in enumerate(z)]
        z = retract_to_budget(trial, effective, budget)
        p = list(map(_softmax, z))
        loss = _expected(p, losses)
        if loss < score:
            best, score = p, loss
    return best


def discretize_dp(losses, costs, byte_budget):
    """Exact multiple-choice knapsack. Return precision names in group order.

    Sparse integer byte keys preserve the MiB lattice without rounding even
    when the residual budget is fractional MiB. Drop dominated prefixes.
    """
    _check(losses, costs)
    if any(not isinstance(c, int) for row in costs for c in row):
        raise ValueError('integer byte costs required')
    remaining = byte_budget - sum(map(min, costs))
    if remaining < 0:
        raise ValueError('infeasible storage budget')
    states = {0: (0., 0)}
    for row, sizes in zip(losses, costs):
        candidates = {}
        base = min(sizes)
        for used, (score, code) in states.items():
            for k, size in enumerate(sizes):
                key = used + size - base
                if key <= remaining:
                    item = (score + row[k], code * 3 + k)
                    if key not in candidates or item < candidates[key]:
                        candidates[key] = item
        states = {}
        best = math.inf
        for key in sorted(candidates):
            if candidates[key][0] < best:
                states[key] = candidates[key]
                best = candidates[key][0]
    _, code = min(states.values())
    result = []
    for _ in costs:
        code, k = divmod(code, 3)
        result.append(OPTIONS[k])
    return result[::-1]


def discretize_joint(losses, costs, byte_budget, routes, active_budget):
    """Exact per-layer storage and expected active-byte caps.

    At each storage cost retain every useful tradeoff between traffic
    and loss. Traffic prices alone can skip feasible discrete optima.
    """
    if len(routes) != len(costs) or not all(0 <= p <= 1 for p in routes):
        raise ValueError('invalid routing probabilities')
    if not math.isfinite(active_budget):
        raise ValueError('invalid active bandwidth target')
    choices = discretize_dp(losses, costs, byte_budget)

    # Charge the minimum precision up front. Use integer numerators at
    # one common binary denominator to avoid summation drift at a cap.
    ratios = [float(p).as_integer_ratio() for p in routes]
    denom = max(d for _, d in ratios)
    weights = [p * (denom // d) for p, d in ratios]
    minimum = list(map(min, costs))
    storage = byte_budget - sum(minimum)
    n, d = active_budget.as_integer_ratio()
    cap = n * denom // d
    if sum(c[OPTIONS.index(q)] * w for q, c, w in zip(choices, costs, weights)) <= cap:
        return choices
    traffic = cap - sum(b * w for b, w in zip(minimum, weights))
    if traffic < 0:
        raise ValueError('infeasible active bandwidth target')
    states = {(0, 0): (0., 0)}
    for row, sizes, base, weight in zip(losses, costs, minimum, weights):
        candidates = {}
        for (used, active), (score, code) in states.items():
            for k, size in enumerate(sizes):
                delta = size - base
                key = (used + delta, active + weight * delta)
                if key[0] <= storage and key[1] <= traffic:
                    item = (score + row[k], code * 3 + k)
                    if key not in candidates or item < candidates[key]:
                        candidates[key] = item
        # Visit in traffic order. A prefix-min tree over the (small)
        # storage lattice detects dominance across both constraints.
        rank = {x: i for i, x in enumerate(sorted({k[0] for k in candidates}), 1)}
        best = [math.inf] * (len(rank) + 1)
        states = {}
        for key in sorted(candidates, key=lambda k: (k[1], k[0])):
            score = candidates[key][0]
            i = rank[key[0]]
            while i and best[i] > score:
                i -= i & -i
            if i:
                continue
            states[key] = candidates[key]
            i = rank[key[0]]
            while i < len(best):
                best[i] = min(best[i], score)
                i += i & -i
    _, code = min(states.values())
    return [OPTIONS[code // 3**i % 3] for i in reversed(range(len(costs)))]


def plan_dpa_tiers(buckets, active_budget_bytes, storage_budget_bytes=None,
                   losses=None, bw_weight=0.):
    """Eight contiguous 32-expert groups/layer. Estimate conditional router
    weights as uniform on [0,1]; runtime precision is capped by stored bits.
    """
    if not buckets or any(len(row) != 8 for row in buckets):
        raise ValueError('expected eight buckets per layer')
    routes = [r for row in buckets for r in row]
    if not all(0 <= r <= 1 for r in routes):
        raise ValueError('invalid bucket probability')
    sizes = tuple(c // 8 for c in SIZES)
    if storage_budget_bytes is None:
        storage_budget_bytes = sizes[-1] * len(routes)
    if losses is None:
        losses = [(1., .3, 0.)] * len(buckets)
    # Split each calibrated layer loss in proportion to its bucket traffic.
    scores = [[r * loss / (sum(layer) or 1) + bw_weight * r * size / (168*MIB)
               for loss, size in zip(row, sizes)]
              for row, layer in zip(losses, buckets) for r in layer]
    choices = discretize_dp(scores, [sizes] * len(routes), storage_budget_bytes)
    bits = [OPTIONS.index(q) + 2 for q in choices]
    base = sizes[0] * math.fsum(routes)
    extra3 = (sizes[1] - sizes[0]) * sum(r for r, b in zip(routes, bits) if b >= 3)
    extra4 = (sizes[2] - sizes[1]) * sum(r for r, b in zip(routes, bits) if b == 4)
    if active_budget_bytes < base or not math.isfinite(active_budget_bytes):
        raise ValueError('infeasible active bandwidth target')

    def active(t):
        return base + extra3 * (1-t) + extra4 * (1-math.sqrt(t))

    lo, hi = 0., 0. if active(0) <= active_budget_bytes else 1.
    for _ in range(60):
        mid = (lo + hi) / 2
        if active(mid) > active_budget_bytes:
            lo = mid
        else:
            hi = mid
    return {'stored_bits': {str(i): bits[8*i:8*i+8] for i in range(len(buckets))},
            'experts_per_bucket': 32, 't_q3': hi, 't_q4': math.sqrt(hi),
            'weight_model': 'uniform_conditional_on_activation',
            'estimated_active_bytes': active(hi),
            'allocated_expert_bytes': sum(sizes[b-2] for b in bits)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-gib', type=float, default=15.2)
    parser.add_argument('--bw-weight', type=float, default=0.)
    parser.add_argument('--active-mib', type=float, help='hard cap on expected routed MiB')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--sensitivity-json', type=Path)
    source.add_argument('--demo-profile', action='store_true')
    parser.add_argument('--mode', choices=['per-layer', 'per-expert'], default='per-layer')
    guard = parser.add_mutually_exclusive_group()
    guard.add_argument('--joint-verification', type=Path, help='validated joint Q2 plan and calibration results')
    guard.add_argument('--archived-unconstrained', action='store_true',
                       help='reproduce legacy research allocations without deployment safeguards')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 0 <= args.bw_weight < math.inf:
        parser.error('invalid bandwidth weight')
    if not 0 < args.budget_gib < math.inf or (args.active_mib is not None and not 0 <= args.active_mib < math.inf):
        parser.error('invalid storage or bandwidth budget')
    budget = int(args.budget_gib * (1 << 30))
    cap = budget - DENSE
    if args.sensitivity_json:
        data = json.loads(args.sensitivity_json.read_text())
        layers = data.get('layers', data)
        profile = [layers[str(i)] for i in range(40)]
    else:
        profile = [{'q2': s, 'q3': .3*s, 'q4': 0., 'p_route': (1+i%8)/144}
                   for i in range(40) for s in [.4 + (i*17 % 40)/20]]
    losses = [[row[q] for q in OPTIONS] for row in profile]
    routes = [row.get('p_route', sum(row.get('buckets', [1/32]*8))/8) for row in profile]
    if args.mode == 'per-expert' and not args.archived_unconstrained:
        parser.error('per-expert DPA is research only, use --archived-unconstrained')
    verified = None
    if args.joint_verification:
        verified = json.loads(args.joint_verification.read_text())
        try:
            authorized = {int(i): OPTIONS.index(name) + 2 for i, name in verified["layers"].items()}
            if set(authorized) != set(range(40)):
                raise ValueError("expected all 40 layers")
            policy(authorized, verified)
        except (ValueError, TypeError, KeyError) as exc:
            parser.error(f'invalid joint verification: {exc}')
    # The exact DP uses three slots per layer. Alias an unavailable Q2
    # to Q3 at its actual price, then translate the selected slots back.
    slots = [(0, 1, 2) if args.archived_unconstrained or (verified and authorized[i] == 2)
             else (1, 1, 2) for i in range(40)]
    costs = [tuple(SIZES[j] for j in row) for row in slots]
    feasible = [[row[j] for j in order] for row, order in zip(losses, slots)]
    # Keep the hard storage constraint separate from the bandwidth price.
    priced = [[loss + args.bw_weight*r*c/(168*MIB) for loss, c in zip(row, sizes)]
              for row, r, sizes in zip(feasible, routes, costs)]
    try:
        if args.mode == 'per-layer' and args.active_mib is not None:
            choices = discretize_joint(priced, costs, cap, routes, args.active_mib * MIB)
        else:
            choices = discretize_dp(priced, costs, cap)
    except ValueError as exc:
        parser.error(str(exc))
    indices = [order[OPTIONS.index(q)] for q, order in zip(choices, slots)]
    choices = [OPTIONS[i] for i in indices]
    if not args.archived_unconstrained:
        try:
            policy({i: k + 2 for i, k in enumerate(indices)}, verified)
        except ValueError as exc:
            parser.error(str(exc))
    allocated = sum(SIZES[k] for k in indices)
    active = math.fsum(SIZES[k]*r for k, r in zip(indices, routes))
    # Compare against the smooth relaxation at the same weighted spend.
    spend = math.fsum(SIZES[k]*(1 + args.bw_weight*r) for k, r in zip(indices, routes))
    p = solve_rco_continuous(feasible, costs, spend,
                             routes, lambda_bw=args.bw_weight)
    meta = dict(budget_bytes=budget, allocated_expert_bytes=allocated,
                mapped_weight_bytes=MAPPED_DENSE+allocated,
                checkpoint_bytes=MAPPED_DENSE+CPU_EMBEDDING+allocated,
                reserve_bytes=DENSE-MAPPED_DENSE,
                estimated_total_gpu_bytes=DENSE+allocated, bw_weight=args.bw_weight,
                expected_loss=sum(row[k] for row, k in zip(losses, indices)),
                estimated_active_bytes=active, continuous_loss=_expected(p, feasible))
    result = {'layers': dict(enumerate(choices)), 'meta': meta}
    if args.mode == 'per-expert':
        buckets = [row.get('buckets', [r]*8 if args.sensitivity_json else
                           [r*j/4.5 for j in range(1, 9)]) for row, r in zip(profile, routes)]
        target = (args.active_mib*MIB if args.active_mib is not None else
                  math.fsum(SIZES[k]/8*r for k, layer in zip(indices, buckets) for r in layer))
        result['dpa'] = plan_dpa_tiers(buckets, target, cap, losses, args.bw_weight)
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
