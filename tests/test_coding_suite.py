import hashlib
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "coding_suite"))
import bench
import host_profile
import validate


class CodingSuiteTests(unittest.TestCase):
    def test_workload_matches_published_order_and_prompts(self):
        tasks = validate.manifest()
        digest = hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, "3b20997c494a68014fca1f1b6714296dbef3d17879bb6e27df2a944d1ae92f4e")
        self.assertEqual(Counter(t["split"] for t in tasks), {"train": 24, "holdout": 12})
        families = {
            s: {(t["language"], t["family"]) for t in tasks if t["split"] == s} for s in ("train", "holdout")
        }
        self.assertTrue(families["train"].isdisjoint(families["holdout"]))

    def test_timing_requires_one_matching_pass(self):
        usage = {"prompt_tokens": 60, "completion_tokens": 207}
        line = "[serve_openai] prompt=60 gen=207 STATS decoded=207 wall_ms=1137.16 decode_gpu_tps=203.50"
        self.assertEqual(bench.timing(["startup", line], usage)["wall_ms"], "1137.16")
        for lines in (
            [],
            [line, line],
            [line + " STATS decoded=1"],
            [line.replace("prompt=60", "prompt=61")],
            [line.replace("decoded=207", "decoded=2")],
            [line + " prefill_new=59"],
            [line + " prefill_new=60 context_parked=1"],
        ):
            with self.assertRaises(ValueError):
                bench.timing(lines, usage)

    def test_capped_reply_counts_the_first_token_only_in_http_usage(self):
        usage = {"prompt_tokens": 84, "completion_tokens": 768}
        line = "[serve_openai] prompt=84 gen=768 STATS decoded=767 wall_ms=4452.94 decode_gpu_tps=182.23"
        self.assertEqual(bench.timing([line], usage, "length")["decoded"], "767")
        with self.assertRaises(ValueError):
            bench.timing([line], usage, "stop")
        with self.assertRaises(ValueError):
            bench.timing([line.replace("decoded=767", "decoded=768")], usage, "length")
        with self.assertRaises(ValueError):
            bench.timing([line.replace("gen=768", "gen=766").replace("decoded=767", "decoded=765")],
                         dict(usage, completion_tokens=766), "length")

    def test_measurement_and_release_parity(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "server.log"
            log.touch()
            out = Path(directory) / "out.csv"

            def complete(port, task, seed, code_only):
                with log.open("a") as f:
                    f.write("[serve_openai] prompt=11 gen=2 STATS decoded=2 wall_ms=25 decode_gpu_tps=100\n")
                return {
                    "choices": [{"finish_reason": "stop", "message": {"content": task["id"]}}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 2},
                }

            with (
                patch.object(bench, "complete", complete),
                patch.object(bench, "check", return_value=True),
                patch.object(bench, "CHECK_JS", log),
                patch("builtins.print"),
                patch.object(sys, "version_info", (3, 11)),
            ):
                bench.capture(8080, log, out)
                with self.assertRaises(FileExistsError):
                    bench.capture(8080, log, out)
            rows = bench.load(out)
            self.assertEqual(len(rows), 36)
            first = next(iter(rows))
            self.assertEqual(rows[first]["reply_sha256"], hashlib.sha256(first.encode()).hexdigest())
            rows[first]["passed"] = "0"
            with self.assertRaises(SystemExit):
                bench.compare(rows, bench.load(out))
            original = out.read_text().splitlines()
            for malformed in (original[:-1], original + [original[-1]]):
                out.write_text("\n".join(malformed) + "\n")
                with self.assertRaises(ValueError):
                    bench.load(out)

    def test_paired_capture_order_and_seeds(self):
        first = list(bench.paired_order(True))
        repeat = list(bench.paired_order(True, reverse=True))
        self.assertEqual(len(first), 72)
        self.assertEqual([arm for _, _, arm in first], [0, 1, 1, 0] * 18)
        tasks = list(bench.TASKS.values())
        for (i, task, arm), (j, other, other_arm) in zip(first, reversed(repeat)):
            self.assertEqual((i, task, arm), (j, other, other_arm))
            self.assertIs(tasks[i], task)

    def test_paired_capture_rejects_missing_or_wrong_arm(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "server.log"
            log.touch()

            def complete(port, task, seed, code_only):
                with log.open("a") as f:
                    f.write("[serve_openai] prompt=11 gen=2 STATS decoded=2 wall_ms=25 decode_gpu_tps=100 pair_trial=1\n")
                return {"choices": [{"finish_reason": "stop", "message": {"content": "x"}}],
                        "usage": {"prompt_tokens": 11, "completion_tokens": 2}}

            with (patch.object(bench, "complete", complete), patch.object(bench, "check", return_value=True),
                  patch.object(bench, "CHECK_JS", log), patch.object(sys, "version_info", (3, 11))):
                for stat in ("pair_trial", "chain_enabled", "verifier_reused"):
                    with self.assertRaisesRegex(ValueError, "out-of-order"):
                        bench.capture(8080, log, root / (stat + "-a"), paired_stat=stat,
                                      candidate_out=root / (stat + "-b"))

    def test_verifier_trials_keep_the_release_outputs(self):
        reference = bench.load(ROOT / "docs/reference/release-c18dada.csv")
        records = {}
        for name in ("target-head-full", "target-head-screened", "verifier-cold", "verifier-reuse",
                     "release-6d6f2b4", "screen-6d6f2b4", "kernels-control", "kernels-trial"):
            rows = bench.load(ROOT / f"docs/reference/{name}.csv")
            with patch("builtins.print"):
                bench.compare(rows, reference)
            if name.startswith(("verifier-", "kernels-")):
                totals = host_profile.aggregate(rows)
                self.assertEqual((totals["cycles"], totals["accepted"], totals["proposed"]), (1973, 6477, 8187))
                self.assertEqual({r["verifier_reused"] for r in rows.values()},
                                 {"1" if name == "verifier-reuse" else "0"})
                records[name] = sum(int(r["slot_builds"]) for r in rows.values())
        self.assertLess(records["verifier-reuse"], records["verifier-cold"])
        self.assertEqual(records["kernels-control"], records["kernels-trial"])

    def test_recorded_pair_parity(self):
        reference = bench.load(ROOT / "docs/reference/precision-production.csv")
        for run in ("chain", "exact", "reverse"):
            control, candidate = (bench.load(ROOT / f"docs/reference/{run}-{arm}.csv")
                                  for arm in ("control", "trial"))
            with patch("builtins.print"):
                bench.compare(control, reference)
                bench.paired_change(control, candidate)
            if run != "chain":
                for rows in (control, candidate):
                    data = host_profile.aggregate(rows)
                    self.assertEqual((data["cycles"], data["accepted"], data["proposed"]), (1973, 6477, 8187))
            else:
                self.assertEqual(sum(int(row["reused"]) for row in candidate.values()), 780)
                self.assertTrue(all(r["reused"] == r["chained"] for r in candidate.values()))

    def test_repeated_pairs_are_joined_by_task_id(self):
        same = dict(reply_sha256="x", decoded_tokens="10", finish="stop", passed="1")
        a = {"x": dict(same, release_ms="10"), "y": dict(same, release_ms="100")}
        b = {"x": dict(same, release_ms="11"), "y": dict(same, release_ms="99")}
        c = dict(reversed(list(a.items())))
        d = {"y": dict(same, release_ms="101"), "x": dict(same, release_ms="9")}
        with patch("builtins.print") as output:
            bench.paired_change(a, b, [(c, d)])
            self.assertIn("0/2 faster", output.call_args.args[0])
        with patch.dict(d["x"], release_ms="nan"), patch("builtins.print"):
            with self.assertRaises(ValueError):
                bench.paired_change(a, b, [(c, d)])

    def test_code_only_is_a_separate_prompt_variant(self):
        task = next(iter(bench.TASKS.values()))
        original = [{"role": "user", "content": task["prompt"]}]
        self.assertEqual(bench.messages(task, False), original)
        self.assertEqual(bench.messages(task, True)[1:], original)
        self.assertEqual(bench.messages(task, True)[0]["role"], "system")

    def test_phase_accounting_and_coverage(self):
        for name in ("a", "b"):
            rows = bench.load(ROOT / f"docs/reference/host-timing-{name}.csv")
            totals = host_profile.aggregate(rows)
            self.assertEqual((totals["cycles"], totals["accepted"], totals["proposed"]), (1973, 6477, 8187))
            first = next(iter(rows.values()))
            with patch.dict(first, timed_cycles="0"), self.assertRaises(ValueError):
                host_profile.aggregate(rows)
            with patch.dict(first, target_queue_ms="999"), self.assertRaises(ValueError):
                host_profile.aggregate(rows)
            with patch.dict(first, target_gpu_ms="1"), self.assertRaises(ValueError):
                host_profile.aggregate(rows)
            with patch("builtins.print"):
                bench.report(rows)

    def test_pooled_rates_keep_failed_time(self):
        rows = bench.load(ROOT / "docs/reference/experts-17758c6.csv").values()
        passed, tokens, wall, gpu, rate, good, gpu_rate = bench.metrics(rows, "release")
        self.assertEqual((passed, tokens), (31, 8415))
        self.assertEqual(
            [round(x, 2) for x in (wall, gpu, rate, good, gpu_rate)], [46.72, 42.95, 180.12, 142.94, 195.92]
        )
        for arm, expected in (("control", 172.83), ("candidate", 174.54)):
            pooled = bench.metrics(rows, arm + "1", arm + "2")
            self.assertEqual(round(pooled[4], 2), expected)
