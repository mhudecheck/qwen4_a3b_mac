"""Seeded fixtures computed independently from the teacher and candidate."""

import random
from datetime import date, timedelta


def expanded(t):
    # Derive the seed from the task name so fixture generation is order independent.
    r = random.Random(35003 + sum((i + 1) * ord(c) for i, c in enumerate(t["id"])))
    ri = r.randint
    pick = r.choice

    def xs():
        return [ri(-7, 8) for _ in range(ri(0, 11))]

    def tree(depth, labels):
        root = pick(["a", "b", "x", ""]) if labels else ri(-4, 6)
        kids = [tree(depth - 1, labels) for _ in range(ri(0, 2))] if depth else []
        return [root, kids]

    def leaves(n):
        todo = [(n, [])]
        out = []
        while todo:
            (label, kids), old = todo.pop()
            if kids:
                todo.extend((c, old + [label]) for c in reversed(kids))
            else:
                out.append(old + [label])
        return out

    def levels(n):
        by = {}

        def visit(node, d):
            v, kids = node
            by[d] = by.get(d, 0) + v
            for child in kids:
                visit(child, d + 1)

        visit(n, 0)
        return [by[d] for d in sorted(by)]

    def obj():
        return {k: pick([None, 0, False, True, "a", ""]) for k in ["x", "b", "a", "toString"] if ri(0, 1)}

    def objkey(v):
        return type(v), v

    results = []
    for i in range(12):
        name = t["id"]
        if name == "balanced_indices":
            a = xs()
            args = [a]
            out = [i for i in range(len(a)) if sum(a[:i]) == sum(a[i + 1 :])]
        elif name == "sum_slices":
            a = xs()
            k = ri(-8, 8)
            args = [a, k]
            out = sum(sum(a[i:j]) == k for i in range(len(a)) for j in range(i + 1, len(a) + 1))
        elif name == "merge_streams":
            streams = [sorted(xs()) for _ in range(ri(0, 5))]
            k = ri(0, 15)
            args = [streams, k]
            out = sorted(v for sub in streams for v in sub)[:k]
        elif name == "server_assignment":
            d = [ri(0, 8) for _ in range(ri(0, 13))]
            k = ri(1, 5)
            args = [d, k]
            free = [0] * k
            out = []
            for dur in d:
                j = min(range(k), key=lambda p: (free[p], p))
                out.append(j)
                free[j] += dur
        elif name == "exact_steps":
            goal = ri(0, 19)
            s = [ri(1, 7) for _ in range(ri(0, 5))]
            args = [goal, s]
            layer = {0}
            out = -1
            for depth in range(goal + 1):
                if goal in layer:
                    out = depth
                    break
                layer = {a + v for a in layer for v in s if a + v <= goal}
        elif name == "independent_sum":
            a = xs()
            args = [a]
            out = max(
                sum(v for i, v in enumerate(a) if mask >> i & 1)
                for mask in range(1 << len(a))
                if not mask & (mask << 1)
            )
        elif name in ("little_words", "bitmap_ids"):
            a = [ri(0, 255) for _ in range(ri(0, 10))]
            args = [a]
            if name == "little_words":
                out = [int.from_bytes(bytes(a[k : k + 2]), "little") for k in range(0, len(a) - 1, 2)]
            else:
                out = [j for j, b in enumerate("".join(f"{v:08b}"[::-1] for v in a)) if b == "1"]
        elif name == "ratio_normalize":
            from fractions import Fraction

            a, b = ri(-50, 50), pick([j for j in range(-15, 16) if j])
            args = [a, b]
            v = Fraction(a, b)
            out = [v.numerator, v.denominator]
        elif name == "residue_inverse":
            a, m = ri(-35, 35), ri(2, 29)
            args = [a, m]
            out = next((i for i in range(m) if a * i % m == 1), None)
        elif name in ("leaf_paths", "depth_totals"):
            a = tree(3, name == "leaf_paths")
            args = [a]
            out = leaves(a) if name == "leaf_paths" else levels(a)
        elif name in ("union_fields", "changed_keys"):
            a, b = obj(), obj()
            args = [a, b]
            keys = sorted(a.keys() | b.keys())
            out = (
                [[k, a.get(k), b.get(k)] for k in keys]
                if name == "union_fields"
                else [k for k in keys if k not in a or k not in b or objkey(a[k]) != objkey(b[k])]
            )
        elif name == "escaped_fields":
            parts = [
                "".join(pick(["a", ",", "\\", "z", ""]) for _ in range(ri(0, 5))) for _ in range(ri(1, 5))
            ]
            s = ",".join(v.replace("\\", "\\\\").replace(",", "\\,") for v in parts)
            args = [s]
            out = parts
        elif name == "decimal_spans":
            s = "".join(pick("10-.a209z.,") for _ in range(ri(0, 25)))
            args = [s]
            out = []
            a = None
            for j, ch in enumerate(s + "#"):
                if ch.isdigit():
                    if a is None:
                        a = j
                elif a is not None:
                    out.append([a, j, s[a:j]])
                    a = None
        elif name == "rotate_samples":
            a = xs()
            k = ri(-40, 40)
            args = [a, k]
            out = [a[(j - k) % len(a)] for j in range(len(a))]
        elif name == "ring_steps":
            n = ri(1, 16)
            a, b = ri(0, n - 1), ri(0, n - 1)
            args = [n, a, b]
            out = min((k for k in range(-n, n + 1) if (a + k) % n == b), key=lambda k: (abs(k), -k))
        elif name == "door_state":
            ev = [pick(["OPEN", "CLOSE", "LOCK", "UNLOCK", "other"]) for _ in range(ri(0, 15))]
            args = [ev]
            state = "closed"
            transitions = {
                ("closed", "OPEN"): "open",
                ("open", "CLOSE"): "closed",
                ("closed", "LOCK"): "locked",
                ("locked", "UNLOCK"): "closed",
            }
            for e in ev:
                state = transitions.get((state, e), state)
            out = [state == "open", state == "locked"]
        elif name == "undo_stack":
            ev = [pick([["undo"], ["add", "abc"], ["add", ""], ["add", "z"]]) for _ in range(ri(0, 15))]
            args = [ev]
            out = ""
            un = 0
            for e in reversed(ev):
                if e[0] == "undo":
                    un += 1
                elif un:
                    un -= 1
                else:
                    out = e[1] + out
        elif name == "day_difference":
            a = date(2000, 1, 1) + timedelta(days=ri(0, 30000))
            v = ri(-100, 350)
            b = a + timedelta(days=v)
            args = [a.isoformat(), b.isoformat()]
            out = v
        elif name == "weekday_number":
            from calendar import monthrange

            y, m, w, k = ri(2000, 2099), ri(1, 12), ri(0, 6), ri(1, 5)
            args = [y, m, w, k]
            ds = [v for v in range(1, monthrange(y, m)[1] + 1) if (date(y, m, v).weekday() + 1) % 7 == w]
            out = ds[k - 1] if k <= len(ds) else None
        elif name == "polygon_area":
            x, y = ri(-12, 12), ri(-12, 12)
            w, h = ri(1, 13), ri(1, 13)
            pts = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
            if ri(0, 1):
                pts = pts[:3]
            if ri(0, 1):
                pts.reverse()
            args = [pts]
            out = w * h if len(pts) == 4 else w * h / 2
        elif name == "box_relation":
            x, y = ri(-5, 5), ri(-5, 5)
            w, h = ri(0, 5), ri(0, 5)
            px, py = ri(x - 1, x + w + 1), ri(y - 1, y + h + 1)
            args = [[x, y, x + w, y + h], [px, py]]
            out = (
                "inside"
                if x < px < x + w and y < py < y + h
                else "boundary"
                if x <= px <= x + w and y <= py <= y + h
                else "outside"
            )
        else:
            raise ValueError(name)
        results.append((args, out))
    return results
