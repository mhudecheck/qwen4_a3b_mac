import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import rco_alloc as alloc


class TestAllocator(unittest.TestCase):
    def test_retraction(self):
        costs = [alloc.SIZES, tuple(c // 2 for c in alloc.SIZES)]
        for mib in (360, 361, 490, 610, 612):
            with self.subTest(mib=mib):
                budget = mib * alloc.MIB
                z = alloc.retract_to_budget([[1, -3, 2], [3, 1, 0]], costs, budget)
                actual = 0
                for row, sizes in zip(z, costs):
                    weights = [math.exp(x - max(row)) for x in row]
                    actual += sum(w*c for w, c in zip(weights, sizes)) / sum(weights)
                self.assertLessEqual(actual, budget + 1e-6)
                self.assertLess(abs(actual/budget - 1), 1e-6)
        with self.assertRaises(ValueError):
            alloc.retract_to_budget([[0]*3]*2, costs, 359*alloc.MIB)

    def test_tangent_descent_at_uniform_budget(self):
        losses = [(4, 1, 0), (.4, .2, 0), (1, .6, 0)]
        routes = [0, .25, .5]
        costs = [alloc.SIZES]*3
        weighted = [[c*(1+2*r) for c in row] for row, r in zip(costs, routes)]
        budget = sum(map(sum, weighted))/3
        p = alloc.solve_rco_continuous(losses, costs, budget, routes, lambda_bw=2)
        for row in p:
            self.assertAlmostEqual(sum(row), 1)
            self.assertGreaterEqual(min(row), 0)
        self.assertLess(alloc._expected(p, losses), sum(map(sum, losses))/3)
        self.assertLessEqual(alloc._expected(p, weighted), budget)
        self.assertAlmostEqual(alloc._expected(p, weighted)/budget, 1, places=6)

    def test_dp_against_exhaustive_search(self):
        losses = [(5, 2, 0), (7, 6, 0), (3, 1, 0), (8, 4, 1)]
        costs = [alloc.SIZES]*4
        with self.assertRaises(ValueError):
            alloc.discretize_dp(losses, costs, 960*alloc.MIB-1)
        for budget in [960*alloc.MIB, 1056*alloc.MIB-1, 1300*alloc.MIB, 2000*alloc.MIB]:
            with self.subTest(budget=budget):
                plan = alloc.discretize_dp(losses, costs, budget)
                chosen = [alloc.OPTIONS.index(q) for q in plan]
                self.assertEqual(len(chosen), 4)
                self.assertLessEqual(sum(alloc.SIZES[k] for k in chosen), budget)
                def score(indices):
                    return sum(row[i] for row, i in zip(losses, indices))
                optimum = min(score(indices) for indices in itertools.product(range(3), repeat=4)
                              if sum(alloc.SIZES[k] for k in indices) <= budget)
                self.assertEqual(score(chosen), optimum)

    def test_joint_constraints_against_exhaustive_search(self):
        losses = [(5, 2, 0), (7, 6, 0), (3, 1, 0), (8, 4, 1)]
        routes = [.5, .125, .75, .25]
        costs = [alloc.SIZES] * 4
        plans = list(itertools.product(range(3), repeat=4))
        for mib in (1100, 1300, 1700):
            for active in (390, 420, 470, 520, 640):
                with self.subTest(mib=mib, active=active):
                    plan = alloc.discretize_joint(losses, costs, mib * alloc.MIB, routes, active * alloc.MIB)
                    def valid(indices):
                        size = [alloc.SIZES[k] for k in indices]
                        return sum(size) <= mib * alloc.MIB and sum(x*r for x, r in zip(size, routes)) <= active * alloc.MIB
                    def score(indices):
                        return sum(row[k] for row, k in zip(losses, indices))
                    chosen = [alloc.OPTIONS.index(q) for q in plan]
                    self.assertTrue(valid(chosen))
                    self.assertEqual(score(chosen), min(score(p) for p in plans if valid(p)))
        with self.assertRaisesRegex(ValueError, 'infeasible active'):
            alloc.discretize_joint(losses, costs, 1800 * alloc.MIB, routes, 390 * alloc.MIB - 1)

    def test_model_sizes(self):
        # Header lengths from the local MLX4 Q4_G128 and hybrid Q3_G64 packs.
        for bits, size in ((3, 15_719_596_032), (4, 18_739_494_912)):
            expected = alloc.MAPPED_DENSE + alloc.CPU_EMBEDDING + 40 * alloc.SIZES[bits-2]
            self.assertEqual(expected, size)

    def test_dpa(self):
        buckets = [[.125]*8]
        target = 40*alloc.MIB
        plan = alloc.plan_dpa_tiers(buckets, target)
        self.assertEqual(plan['stored_bits']['0'], [4]*8)
        t3, t4 = plan['t_q3'], plan['t_q4']
        self.assertTrue(0 < t3 < t4 < 1)
        self.assertAlmostEqual((240+96*(1-t3)+72*(1-t4))/8, 40)
        self.assertLessEqual(plan['estimated_active_bytes'], target)
        tight = alloc.plan_dpa_tiers(buckets, target, 240*alloc.MIB)
        self.assertEqual(tight['stored_bits']['0'], [2]*8)
        with self.assertRaises(ValueError):
            alloc.plan_dpa_tiers(buckets, 29*alloc.MIB)

    def cli(self, *args):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'plan.json'
            script = Path(alloc.__file__)
            subprocess.run([sys.executable, '-B', str(script), *args, '--output', str(path)], check=True)
            result = json.loads(path.read_text())
        layers, meta = result['layers'], result['meta']
        self.assertEqual(set(layers), set(map(str, range(40))))
        self.assertLessEqual(set(layers.values()), set(alloc.OPTIONS))
        sizes = dict(zip(alloc.OPTIONS, alloc.SIZES))
        total = sum(sizes[q] for q in layers.values())
        self.assertEqual(meta['allocated_expert_bytes'], total)
        self.assertEqual(meta['estimated_total_gpu_bytes'], total + alloc.DENSE)
        self.assertLessEqual(total + alloc.DENSE, meta['budget_bytes'])
        return result

    def test_demo(self):
        self.cli('--demo-profile')

    def test_active_limit(self):
        cap = 430
        plan = self.cli('--demo-profile', '--budget-gib', '18', '--active-mib', str(cap))
        meta = plan['meta']
        self.assertLessEqual(meta['estimated_active_bytes'], cap * alloc.MIB)
        self.assertEqual(meta['mapped_weight_bytes'] + meta['reserve_bytes'], meta['estimated_total_gpu_bytes'])
        self.assertEqual(meta['mapped_weight_bytes'] + alloc.CPU_EMBEDDING, meta['checkpoint_bytes'])

    def test_exact_joint_authorization(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile, evidence = Path(tmp) / 'scores.json', Path(tmp) / 'joint.json'
            profile.write_text(json.dumps({str(i): {'q2': 0, 'q3': 1, 'q4': 2} for i in range(40)}))
            plan = {str(i): 'q2' if i in (3, 11) else 'q3' for i in range(40)}
            report = dict(layers=plan, insensitive=[3, 11], joint_q2=[3, 11],
                          passed=True, rows=128, joint_kl=.02, max_kl=.03)
            evidence.write_text(json.dumps(report))
            assigned = self.cli('--sensitivity-json', str(profile), '--joint-verification', str(evidence))
            self.assertEqual(assigned['layers'], plan)

    def test_bandwidth_price(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'profile.json'
            data = {str(i): {'q2': 1, 'q3': .3, 'q4': 0, 'p_route': .8 if i < 20 else .01}
                    for i in range(40)}
            path.write_text(json.dumps({'layers': data}))
            args = ('--sensitivity-json', str(path), '--budget-gib', '18')
            free = self.cli(*args)
            safe = self.cli(*args, '--bw-weight', '2')
            self.assertNotIn('q2', safe['layers'].values())
            priced = self.cli(*args, '--bw-weight', '2', '--archived-unconstrained')
        self.assertLess(priced['meta']['estimated_active_bytes'], free['meta']['estimated_active_bytes'])
        for i in range(40):
            self.assertEqual(priced['layers'][str(i)], 'q2' if i < 20 else 'q4')


if __name__ == '__main__':
    unittest.main()
