"""Offline contract tests. Never construct a real network connection."""
from collections import Counter
import contextlib
import csv
from decimal import Decimal as D
from hashlib import sha256
import json
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import deepseek
import difficulty
import openrouter_r1 as r1
import pilot
import random_swapper
import verify_val
from blocksworld import DATA, load_problem, validate
from evaluate import PLAN, evaluate
from mock_planner import solve
from prompts import inverse, render_plan


class FidelityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = r1.cohort()
        cls.jobs = list(r1.jobs(pilot.problems(), cls.records, 8192, "deepinfra"))

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("openrouter_r1.live_transport", side_effect=AssertionError))
        self.enterContext(patch("deepseek.HTTPSConnection", side_effect=AssertionError))

    def simulate(self, n, budget="1.50", transport=None):
        return pilot.run("mock", n, 8192, D(budget), self.root, transport, r1.MODEL, "r1-8192", "deepinfra")

    def response(self):
        p, mid, body = self.jobs[0]
        return r1.mock_response(p, self.records[mid]["mapping"], 0, body, 0)

    def call(self, response):
        p, mid, body = self.jobs[0]
        return deepseek.attempt(p, self.records[mid]["mapping"], body,
                                lambda b: response, router_account=r1.account)

    def test_r1_request(self):
        body = self.jobs[0][2]
        self.assertEqual(body["model"], "deepseek/deepseek-r1-0528")
        self.assertEqual(body["max_tokens"], 8192)
        self.assertEqual((body["temperature"], body["top_p"]), (0.6, 0.95))
        self.assertEqual(body["provider"]["only"], ["deepinfra"])
        self.assertFalse(body["provider"]["allow_fallbacks"])
        self.assertTrue(body["provider"]["require_parameters"])
        self.assertFalse({"thinking", "reasoning_effort", "tools", "models"} & body.keys())
        self.assertEqual(body["provider"]["max_price"], {"prompt": .5, "completion": 2.15, "request": 0})
        self.assertEqual(r1.payload("test", 4096)["max_tokens"], 4096)
        with self.assertRaises(ValueError):
            r1.payload("test", 8192, "unreviewed")
        conn = Mock()
        conn.getresponse.return_value.read.return_value = b"{}"
        conn.getresponse.return_value.getheader.return_value = None
        deepseek._exchange(conn, body, "fake", r1.PATH)
        self.assertEqual(conn.request.call_args.args[:2], ("POST", "/api/v1/chat/completions"))

    def test_router_response(self):
        response = self.response()
        data = response[1]
        data["choices"][0]["message"]["reasoning"] = "private"
        del data["usage"]["completion_tokens_details"]
        data["usage"]["cost_details"] = {"upstream_inference_cost": 0.01}
        row = self.call(response)
        self.assertEqual(row["status"], "valid")
        self.assertEqual(row["serving_provider"], "DeepInfra")
        self.assertEqual(row["returned_model"], r1.MODEL)
        self.assertIsNone(row["usage"]["reasoning_tokens"])
        self.assertNotIn("private", str(row))
        self.assertEqual(row["cost_details"], data["usage"]["cost_details"])
        self.assertEqual(row["reported_usd"], D("0.00149"))

    def test_no_substitution(self):
        for key in ("model", "provider"):
            response = self.response()
            response[1][key] = "other"
            row = self.call(response)
            self.assertEqual(row["status"], "malformed_response")
            self.assertIsNone(row["canonical_plan"])
        response = self.response()
        del response[1]["model"]
        self.assertEqual(self.call(response)["status"], "malformed_response")

    def test_usage_and_budget(self):
        self.assertEqual(r1.cost(1000, 2000), D(".0048"))
        self.assertEqual(r1.forecast(self.jobs[:9], pilot.bounds)[1], D(".1659562"))
        self.assertEqual(r1.forecast(self.jobs, pilot.bounds)[1], D("3.318146"))
        self.assertGreater(r1.forecast(self.jobs, pilot.bounds, 250)[1], D("13"))
        post = Mock()
        self.assertEqual(self.simulate(1, "0.001", post)["attempts"], 0)
        post.assert_not_called()
        with self.assertRaises(ValueError):
            self.simulate(1, "1.51")
        with self.assertRaises(ValueError):
            pilot.run("mock", 1, 8192, D(1), self.root, model=r1.MODEL, experiment="flash-8192")

    def test_unknown_cost_and_timeout(self):
        response = self.response()
        del response[1]["usage"]["cost"]
        reserve = pilot.maximum(self.jobs[0][2])
        self.assertEqual(r1.charge(self.call(response), reserve), (reserve, True))
        post = Mock(side_effect=TimeoutError)
        for _ in range(2):
            summary = self.simulate(1, transport=post)
            self.assertEqual(summary["stop"], "review required")
            self.assertEqual(summary["ledger_usd"], reserve)
        post.assert_called_once()

    def test_cumulative_preview_no_dispatch(self):
        row = dict(mode="live", run_id="previous", ledger_usd="1.49", review=False, attempt=1)
        journal = self.root/"live.jsonl"
        journal.write_text(json.dumps(row)+"\n")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            pilot.run("dry-run", 1, 8192, D("1.50"), self.root, model=r1.MODEL, experiment="r1-8192")
        self.assertIn("Previous live peak ledger USD 1.49", out.getvalue())
        self.assertIn("Budget insufficient", out.getvalue())
        self.assertEqual(list(self.root.iterdir()), [journal])

    def test_cost_missing_reservation_and_overrun(self):
        response = self.response()
        del response[1]["usage"]["cost"]
        post = Mock(return_value=response)
        summary = self.simulate(1, transport=post)
        self.assertEqual(summary["stop"], "review required")
        self.assertEqual(summary["ledger_usd"], pilot.maximum(self.jobs[0][2]))
        post.assert_called_once()
        response[1]["usage"]["cost"] = 0.10
        self.assertEqual(r1.charge(self.call(response), D("0.02")), (D("0.10"), True))

    def test_jobs_and_mapping_ids(self):
        self.assertEqual(len(self.jobs), 180)
        self.assertEqual(len({(p.id, k) for p, k, _ in self.jobs}), 180)
        self.assertEqual(Counter(mid for _, mid, _ in self.jobs), {k: 20 for k in self.records})
        self.assertEqual(len({p.id for p, _, _ in self.jobs[:9]}), 1)
        self.assertNotIn("synthetic-v1", self.records)
        self.assertEqual(len({p for p, _, _ in self.jobs}), 20)
        self.assertEqual({len(p.objects) for p, _, _ in self.jobs}, {3, 4})
        self.assertNotEqual(self.jobs[0][1], self.jobs[9][1])
        self.assertEqual(self.jobs[0][2]["messages"], next(pilot.jobs())[2]["messages"])

    def test_resume_isolation(self):
        sentinel = self.root/"live.jsonl"
        sentinel.write_text("untouched")
        self.assertEqual(self.simulate(1)["attempts"], 9)
        self.assertEqual(self.simulate(2)["attempts"], 18)
        self.assertEqual(self.simulate(2)["attempts"], 18)
        rows = pilot.read_rows(self.root/"mock.r1-8192.jsonl")
        self.assertEqual(len({r["evaluation_id"] for r in rows}), 18)
        self.assertEqual(sentinel.read_text(), "untouched")
        self.assertFalse((self.root/"live.r1-8192.jsonl").exists())

    def test_random_reproducible_reversible(self):
        rows = list(random_swapper.generate())
        self.assertEqual(rows, list(random_swapper.load().values()))
        self.assertEqual(len(rows), 4)
        for row in rows:
            mapping = row["mapping"]
            self.assertEqual(len(inverse(mapping)), 14)
            self.assertTrue(set(mapping).isdisjoint(mapping.values()))
            self.assertEqual(evaluate(self.jobs[0][0], render_plan(PLAN, mapping), mapping).status, "valid")
            with self.assertRaises(ValueError):
                inverse(mapping | {"a": mapping["b"]})

    def test_collection_integrity(self):
        def checksum(path):
            return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        manifest = DATA/"planbench-manifest.csv"
        self.assertEqual(checksum(manifest), "7b1c76028960a1e61a7b70a3a0ed015bea195647b7f64fd11f79ae027444dd15")
        with manifest.open() as f:
            entries = list(csv.DictReader(f))
        self.assertEqual(len(entries), 603)
        for r in entries:
            self.assertEqual(checksum(DATA/r["local_path"]), r["sha256_lf"])
        problems = [load_problem(path) for path, _ in difficulty.population()]
        self.assertEqual(len({p.id for p in problems}), 600)
        self.assertEqual(Counter(len(p.objects) for p in problems), {3: 100, 4: 445, 5: 55})

    def test_independent_optimal_lengths(self):
        for n, expected in difficulty.EXPECTED.items():
            group = [p for p in pilot.problems() if len(p.objects) == n]
            self.assertEqual([len(solve(p)) for p in group], expected)
            self.assertEqual([difficulty.independent_length(p) for p in group], expected)
            self.assertTrue(all(validate(p, solve(p)).status == "valid" for p in group))

    def test_val_harness_only(self):
        for label, path, plan, expected in verify_val.cases():
            self.assertEqual(validate(load_problem(path), plan).status, expected, label)
        self.assertEqual(verify_val.verdict(0, "Plan valid\n"), "valid")
        self.assertEqual(verify_val.verdict(1, "Goal not satisfied\nPlan invalid\n"), "unsatisfied_goal")
        self.assertEqual(verify_val.verdict(1, "Plan failed to execute\n"), "illegal_action")
        with self.assertRaises(RuntimeError):
            verify_val.verdict(1, "Parser error")
