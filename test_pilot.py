import contextlib
from decimal import Decimal as D
from functools import partial
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import deepseek
from comparison import summarize
from deepseek import FLASH, PRO, attempt, costs
from evaluate import PLAN
import pilot
from prompts import IDENTITY, SYNTHETIC, render_plan


def reply(text=render_plan(PLAN), stop="stop"):
    return {"id": "fake-1", "model": "fake-model",
            "choices": [{"message": {"content": text, "reasoning_content": "SECRET_TRACE"},
                         "finish_reason": stop}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 200, "total_tokens": 300,
                      "prompt_cache_hit_tokens": 20, "prompt_cache_miss_tokens": 80,
                      "completion_tokens_details": {"reasoning_tokens": 150}}}


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.problem, _, self.body = next(pilot.jobs())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.http = self.enterContext(patch("deepseek.HTTPSConnection", side_effect=AssertionError))
        self.key = self.enterContext(patch("pilot.live_transport", side_effect=AssertionError))

    def result(self, data, mapping=IDENTITY, code=200):
        return attempt(self.problem, mapping, self.body, lambda b: (code, data, "fake-request"))

    def simulate(self, post, budget="1", count=1, limit=3072):
        return pilot.run("mock", count, limit, D(budget), self.root, post)

    def test_requests(self):
        jobs = list(pilot.jobs())
        self.assertEqual(len(jobs), 80)
        self.assertEqual(len({(p.id, c, b["model"]) for p, c, b in jobs}), 80)
        for i, (p, c, body) in enumerate(jobs):
            self.assertEqual(body, dict(model=FLASH if i % 4 < 2 else PRO,
                messages=[{"role": "user", "content": pilot.render_prompt(p, pilot.MAPPINGS[c])}],
                thinking={"type": "enabled"}, reasoning_effort="high", stream=False, max_tokens=3072))
            self.assertNotIn(render_plan(PLAN), body["messages"][0]["content"])
        self.assertEqual(next(pilot.jobs(91))[2]["max_tokens"], 91)

    def test_wire_format_on_fake_connection(self):
        self.assertEqual(deepseek.HOST, "api.deepseek.com")
        for model in (FLASH, PRO):
            conn = Mock()
            response = conn.getresponse.return_value
            response.status = 200
            response.getheader.return_value = "fake-id"
            response.read.return_value = json.dumps(reply()).encode()
            body = self.body | {"model": model}
            got = deepseek._exchange(conn, body, "offline-test-only")
            self.assertEqual(got, (200, reply(), "fake-id"))
            method, path, raw, headers = conn.request.call_args.args
            self.assertEqual((method, path), ("POST", "/chat/completions"))
            self.assertEqual(json.loads(raw), body)
            self.assertEqual(headers["Content-Type"], "application/json")
            self.assertEqual(headers["Authorization"], "Bearer offline-test-only")
            response.read.return_value = b"broken JSON"
            self.assertIsNone(deepseek._exchange(conn, body, "offline-test-only")[1])

    def test_ledger_loss_blocks_restart(self):
        self.simulate(None)
        (self.root / "mock.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "shorter"):
            self.simulate(None)

    def test_default_and_mock_are_offline(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            with patch.object(pilot,"run",partial(pilot.run,root=self.root)):
                pilot.main([])
                pilot.main(["--dry-run", "--problems", "1"])
            self.simulate(None)
        self.assertIn("requests: 4", output.getvalue())
        self.assertIn("requests: 80", output.getvalue())
        self.key.assert_not_called()
        self.http.assert_not_called()
        self.assertFalse((self.root / "live.jsonl").exists())

    def test_answers_and_translation(self):
        for mapping in (IDENTITY, SYNTHETIC):
            raw = " \n" + render_plan(PLAN, mapping) + "\r\n"
            row = self.result(reply(raw), mapping)
            self.assertEqual(row["raw_answer"], raw)
            self.assertEqual(row["status"], "valid")
            self.assertEqual(row["canonical_plan"], PLAN)
            self.assertEqual(len(row["states"]), 5)
            self.assertEqual(row["request_id"], "fake-request")
            self.assertEqual(row["returned_model"], "fake-model")
            self.assertNotIn("SECRET_TRACE", str(row))

    def test_outcomes(self):
        for text, stop, expected in [
            ("(unstack b c)", "stop", "unsatisfied_goal"), ("(pick-up c)", "stop", "illegal_action"),
            ("", "stop", "empty_answer"), (None, "stop", "empty_answer"),
            (render_plan(PLAN), "length", "truncated"), ("", "length", "truncated"),
            (None, "content_filter", "refused"), ("", "unexpected", "malformed_response"),
            (render_plan(PLAN)+"\nDone", "stop", "unparseable_output")]:
            with self.subTest(text=text, stop=stop):
                self.assertEqual(self.result(reply(text, stop))["status"], expected)
        self.assertEqual(self.result(reply(), {})["status"], "invalid_mapping")
        data = reply("")
        data["choices"][0]["message"]["reasoning_content"] = render_plan(PLAN)
        self.assertEqual(self.result(data)["status"], "empty_answer")
        data["choices"][0]["message"]["refusal"] = "refused"
        self.assertEqual(self.result(data)["status"], "refused")
        with patch("deepseek.evaluate", side_effect=RuntimeError):
            self.assertEqual(self.result(reply())["status"], "internal_error")

    def test_missing_fields_and_malformed(self):
        data = reply()
        data["usage"] = {"prompt_tokens": 100, "completion_tokens": 200}
        del data["id"], data["model"]
        row = self.result(data)
        self.assertIsNone(row["usage"]["reasoning_tokens"])
        self.assertIsNone(row["usage"]["total_tokens"])
        self.assertEqual(row["cost_usd"], costs(FLASH, 100, 200))
        del data["usage"]
        self.assertIsNone(self.result(data)["cost_usd"])
        for bad in (None, [], {}, {"choices": []}, {"choices": [{"finish_reason": "stop"}]}):
            self.assertEqual(self.result(bad)["status"], "malformed_response")

    def test_http_errors(self):
        for code in (401, 429, 500, 503):
            row = self.result({"error": {"message": "private detail"}}, code=code)
            self.assertEqual((row["status"], row["http_status"]), ("api_error", code))
            self.assertNotIn("private detail", str(row))

    def test_decimal_cache_and_reasoning(self):
        row = self.result(reply())
        self.assertEqual(row["usage"]["reasoning_tokens"], 150)
        self.assertEqual(row["cost_usd"]["peak"], D("0.00026412"))
        self.assertEqual(row["cost_usd"]["off_peak"], D("0.00013206"))
        self.assertEqual(costs(PRO, 100, 200, 20)["peak"], D("0.00089848"))
        self.assertEqual(costs(PRO, 100, 200)["off_peak"], D("0.000462"))
        data = reply()
        del data["usage"]["prompt_cache_hit_tokens"]
        self.assertEqual(self.result(data)["cost_usd"], row["cost_usd"])
        data["usage"]["total_tokens"] = 900
        self.assertIsNone(self.result(data)["cost_usd"])

    def test_budget_before_dispatch_and_resume(self):
        post = Mock(return_value=(200, reply(), None))
        bound = pilot.maximum(self.body)
        first = self.simulate(post, str(bound - D("0.000000001")))
        self.assertEqual(first["attempts"], 0)
        post.assert_not_called()
        second = self.simulate(post, str(bound))
        self.assertEqual(second["attempts"], 1)
        third = self.simulate(post, str(bound))
        self.assertEqual(third["ledger_usd"], D("0.00026412"))
        self.assertEqual(post.call_count, 1)
        self.assertIn("budget stop", third["stop"])
        self.assertEqual(third["models"][FLASH]["pairs"]["incomplete"], 1)
        self.assertIsNone(third["models"][PRO]["overall"]["planning"]["rate"])

    def test_timeout_reserves_and_stops(self):
        post = Mock(side_effect=TimeoutError("sensitive detail"))
        for _ in range(2):
            summary = self.simulate(post)
            self.assertEqual(summary["stop"], "review required")
            self.assertEqual(summary["ledger_usd"], pilot.maximum(self.body))
            self.assertIsNone(summary["models"][FLASH]["cost_usd"]["peak"]["total"])
        post.assert_called_once()
        self.assertNotIn("sensitive detail", (self.root / "mock.jsonl").read_text())

    def test_missing_cost_stops_on_success(self):
        data = reply()
        del data["usage"]
        post = Mock(return_value=(200, data, None))
        summary = self.simulate(post)
        self.assertEqual(summary["attempts"], 1)
        self.assertEqual(summary["ledger_usd"], pilot.maximum(self.body))
        self.assertEqual(summary["stop"], "review required")

    def test_interruption_blocks_resume(self):
        post = Mock(side_effect=KeyboardInterrupt)
        with self.assertRaises(KeyboardInterrupt):
            self.simulate(post)
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            self.simulate(post)
        post.assert_called_once()

    def test_extend_without_duplicates_or_mixing(self):
        sentinel = self.root / "live.jsonl"
        sentinel.write_text("unrelated simulated ledger")
        self.simulate(None)
        self.simulate(None, count=2)
        self.simulate(None, count=2)
        self.assertEqual(len((self.root / "mock.jsonl").read_text().splitlines()), 8)
        self.assertEqual(sentinel.read_text(), "unrelated simulated ledger")
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            self.simulate(None, count=2, limit=1024)

    def test_pair_denominators(self):
        rows = []
        for i, pair in enumerate([("valid", "valid"), ("valid", "illegal_action"),
                                  ("unsatisfied_goal", "valid"), ("illegal_action", "illegal_action"),
                                  ("unparseable_output", "valid"), ("api_error", "truncated")]):
            for condition, status in zip(pilot.MAPPINGS, pair):
                rows.append(dict(problem=i, condition=condition, model=FLASH, status=status,
                                 latency_s=1, cost_usd=None, usage=deepseek.usage_fields({})))
        stats = summarize(rows, range(7))[FLASH]
        self.assertEqual(stats["pairs"], dict(SS=1, SF=1, FS=1, FF=1, excluded=2, incomplete=1))
        self.assertEqual(stats["overall"]["observed"]["d"], 12)
        self.assertEqual(stats["overall"]["planning"]["d"], 9)
        self.assertEqual(stats["overall"]["format_ok"]["d"], 10)
        self.assertEqual(stats["overall"]["truncated"]["n"], 1)
        self.assertEqual(stats["infrastructure"], 1)
        self.assertIsNone(stats["tokens"]["reasoning_tokens"]["mean"])

    def test_full_fixture_accounting(self):
        summary = self.simulate(None, count=20)
        rows = [json.loads(line) for line in (self.root / "mock.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 80)
        self.assertEqual(summary["ledger_usd"], D("0.221944640"))
        self.assertNotIn("MOCK_PRIVATE_TRACE", str(rows))
        for model, valid in [(FLASH, 19), (PRO, 21)]:
            m = summary["models"][model]
            self.assertEqual(m["counts"]["valid"], valid)
            self.assertEqual(sum(m["counts"].values()), 40)
            self.assertEqual(sum(m["pairs"].values()), 20)
            self.assertEqual(sum(r["status"] == "valid" for r in rows if r["model"] == model), valid)
