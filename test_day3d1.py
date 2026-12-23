"""Offline regression tests and a controlled-delay mock benchmark."""
from collections import Counter
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
from time import perf_counter, sleep
import unittest
from unittest.mock import patch

from evaluate import PLAN
from extraction import compare, extract, FORMAT, STRICT
import openrouter_r1 as r1
import pilot
from prompts import render_plan
import replay


class ExtractionTests(unittest.TestCase):
    problem = next(pilot.problems())
    plan = render_plan(PLAN)
    plain = plan.replace("(", "").replace(")", "")

    def test_formats(self):
        for text in [self.plan, self.plain, " \n" + self.plain.replace("\n", "\n \n\t") + " ",
                     "```text\n" + self.plan + "\n```", "```\n" + self.plain + "\n```"]:
            result = extract(self.problem, text)
            self.assertEqual(result["canonical_plan"], list(map(list, PLAN)))
            self.assertEqual(result["status"], "valid")
        self.assertEqual(extract(self.problem, self.plain, policy=STRICT)["status"], "unparseable_output")

    def test_rejections(self):
        for text in ["UNSTACK b c", "unstack B c", "unstack b", "unstack b c)", "(unstack b c",
                     "1. unstack b c", self.plan+"\nDone", "Plan:\n"+self.plan,
                     self.plan+"\nOR\n"+self.plan, ("```\n"+self.plan+"\n```\n")*2,
                     "```\n"+self.plan, self.plan+"\n```", self.plan+"\n(pick-up a) (put-down a)"]:
            self.assertEqual(extract(self.problem, text)["status"], "unparseable_output", text)

    def test_no_semantic_repair(self):
        self.assertEqual(extract(self.problem, "unstack b c")["status"], "unsatisfied_goal")
        result = extract(self.problem, self.plain+"\npick-up b")
        self.assertEqual((result["status"], result["index"], len(result["canonical_plan"])),
                         ("illegal_action", 5, 5))

    def test_nonplans(self):
        for status in ("truncated", "refused", "empty_answer", "api_error", "malformed_response"):
            row = dict(raw_answer=self.plain, status=status, reason="keep", index=None,
                       canonical_plan=None, extracted_plan=None, states=None)
            for result in compare(row, self.problem, {}).values():
                self.assertEqual((result["status"], result["operations"]), (status, []))

    def test_historical_replay(self):
        if not (pilot.RESULTS/"live.r1-8192.jsonl").exists():
            self.skipTest("Local historical journals unavailable")
        counts = Counter()
        for row, outcomes in replay.observations():
            if row.get("experiment") == "r1-8192" and row["attempt"] > 9:
                continue
            self.assertEqual(outcomes[STRICT]["status"], row["status"])
            counts[row["status"], outcomes[FORMAT]["status"]] += 1
            if row["status"] == "unparseable_output":
                if row["model"] == r1.MODEL:
                    self.assertEqual(row["mapping_id"], "hf-988a2b4ef2dee980-0003")
                    self.assertEqual(row["problem"], self.problem.id)
                    self.assertEqual(outcomes[FORMAT]["canonical_plan"], list(map(list, PLAN)))
                    self.assertEqual(len(outcomes[FORMAT]["operations"]), 4)
                else:
                    self.assertEqual(row["problem"], "generated_basic_3/instance-9")
                    self.assertEqual(outcomes[FORMAT]["reason"], "Unknown action: UNSTACK")
        self.assertEqual(counts, {("valid","valid"):179, ("truncated","truncated"):28,
                                  ("unparseable_output","valid"):1, ("unparseable_output","unparseable_output"):1})


class Synthetic:
    """Exact same canned valid answers and per-job delays for either worker count."""
    def __init__(self, delay=0, group=1, incident=None):
        cohort = r1.cohort()
        self.jobs = list(r1.jobs(pilot.problems(), cohort, 8192, r1.PROVIDER))[:18]
        self.responses = {pilot.encode(b): (i, r1.mock_response(p, cohort[mid]["mapping"], 0, b, 0))
                          for i, (p, mid, b) in enumerate(self.jobs)}
        self.delay, self.incident = delay, incident
        self.lock = Lock()
        self.calls = Counter()
        self.active = self.peak = 0
        self.barrier = Barrier(group, timeout=5)

    def __call__(self, body):
        i, response = self.responses[pilot.encode(body)]
        with self.lock:
            self.calls[i] += 1
            self.active += 1
            self.peak = max(self.active, self.peak)
        try:
            if i < self.barrier.parties:
                self.barrier.wait()
            if i == 0 and self.incident and self.incident != "pricing":
                raise self.incident
            if i or not self.incident:
                sleep(self.delay * (1 + (3-i%4)/4))
            return response
        finally:
            with self.lock:
                self.active -= 1

    def simulate(self, root, concurrency, count=1, budget=D("1.50")):
        return pilot.run("mock", count, 8192, budget, root, self, r1.MODEL, "r1-8192",
                         r1.PROVIDER, concurrency=concurrency)


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root/"mock.r1-8192.jsonl"
        for name in ("pilot.live_transport", "openrouter_r1.live_transport"):
            self.enterContext(patch(name, side_effect=AssertionError))

    def test_resume(self):
        post = Synthetic(.025, 1)
        post.simulate(self.root, 1)
        prefix = self.path.read_bytes()
        summary = post.simulate(self.root, 4, 2, D("4.50"))
        post.simulate(self.root, 1, 2)
        self.assertTrue(self.path.read_bytes().startswith(prefix))
        rows = pilot.read_rows(self.path)
        self.assertEqual(post.calls, Counter(range(18)))
        self.assertEqual([r["attempt"] for r in rows], list(range(1,19)))
        self.assertEqual(sorted(r["completion_order"] for r in rows), list(range(1,19)))
        self.assertEqual(summary["ledger_usd"], 18*r1.cost(400,600))
        self.assertEqual([r["request"] for r in rows], [b for _,_,b in post.jobs])

    def test_out_of_order(self):
        post = Synthetic(.045, 4)
        post.simulate(self.root, 4)
        rows = pilot.read_rows(self.path)
        self.assertEqual(post.peak, 4)
        self.assertGreater(rows[0]["completion_order"], rows[3]["completion_order"])
        self.assertEqual(post.calls, Counter(range(9)))

    def test_budget_while_active(self):
        post = Synthetic(.02, 2)
        cap = sum(pilot.maximum(b) for _,_,b in post.jobs[:2])
        summary = post.simulate(self.root, 4, budget=cap)
        self.assertEqual(post.peak, 2)
        self.assertEqual(summary["attempts"], 9)
        previous = summary["ledger_usd"]
        summary = post.simulate(self.root, 4, 2, previous + pilot.maximum(post.jobs[9][2]))
        self.assertEqual(summary["attempts"], 10)
        self.assertEqual(summary["ledger_usd"], previous + r1.cost(400,600))
        self.assertIn("budget stop", summary["stop"])

    def test_timeout_drains_then_blocks(self):
        post = Synthetic(.04, 4, TimeoutError)
        for n in (4, 1):
            summary = post.simulate(self.root, n)
            self.assertEqual(summary["stop"], "review required")
            self.assertEqual(summary["ledger_usd"], pilot.maximum(post.jobs[0][2])+3*r1.cost(400,600))
        self.assertEqual(post.calls, Counter(range(4)))
        self.assertEqual([r["status"] for r in pilot.read_rows(self.path)], ["api_error"]+["valid"]*3)

    def test_unknown_or_unexpected_charge(self):
        for amount in (None, .002):
            with TemporaryDirectory() as root:
                post = Synthetic(.04, 4, "pricing")
                post.responses[pilot.encode(post.jobs[0][2])][1][1]["usage"]["cost"] = amount
                summary = post.simulate(Path(root), 4)
                self.assertEqual(summary["stop"], "review required")
                charge = pilot.maximum(post.jobs[0][2]) if amount is None else D(str(amount))
                self.assertEqual(summary["ledger_usd"], charge+3*r1.cost(400,600))
                self.assertEqual(post.calls, Counter(range(4)))

    def test_interruption(self):
        post = Synthetic(.01, 4, KeyboardInterrupt)
        with self.assertRaises(KeyboardInterrupt):
            post.simulate(self.root, 4)
        events = pilot.read_rows(self.root/"mock.pending")
        self.assertEqual([e["attempt"] for e in events if "reserved_usd" in e], [1,2,3,4])
        self.assertEqual({e["settled"]["attempt"] for e in events if "settled" in e}, {2,3,4})
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            post.simulate(self.root, 1)
        self.assertEqual(post.calls, Counter(range(4)))

    def test_invalid_settings(self):
        post = Synthetic()
        with self.assertRaises(ValueError):
            post.simulate(self.root, 0)
        with self.assertRaises(ValueError):
            pilot.run("mock", 1, 3072, D("4.50"), self.root)
        self.assertFalse(post.calls)


if __name__ == "__main__":
    for n in (1,4):
        with TemporaryDirectory() as root:
            post = Synthetic(.08)
            start = perf_counter()
            summary = post.simulate(Path(root), n, 2)
            duration = perf_counter()-start
            valid = sum(v.get("valid", 0) for v in summary["models"][r1.MODEL].values())
            duplicates = sum(post.calls.values())-len(post.calls)
            print(f"mock workers={n} wall={duration:.4f}s peak={post.peak} valid={valid} "
                  f"duplicates={duplicates} USD={summary['ledger_usd']}")
            assert valid == 18 and post.peak == n and not duplicates
            assert summary["ledger_usd"] == 18*r1.cost(400,600)
