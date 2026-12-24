"""Offline Day 4D contract tests. Only temporary mock dispatch."""
from collections import Counter
import contextlib
from decimal import Decimal as D
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import diagnose_sft as d
import diagnostic_report as dr
import pilot
from prompts import IDENTITY, render_prompt


class Diagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = d.build()
        cls.a = cls.data["batches"]["control"]
        cls.b = cls.data["batches"]["budget"]

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root/"day4d/mock"
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        for target in ("socket.socket","openrouter_r1.HTTPSConnection","openrouter_r1.live_transport"):
            self.enterContext(patch(target,side_effect=AssertionError))

    def run_stage(self,stage,post=None,cap=None):
        return d.execute("mock",stage,cap,4,root=self.root,inputs=self.data,transport=post)

    def test_parent_and_semantics(self):
        original = {r["problem"]:r for r in self.a}
        self.assertEqual(len(original),50)
        self.assertEqual(len({r["structural"] for r in self.a}),50)
        self.assertFalse(set(original) & {p.id for p in pilot.problems()})
        self.assertEqual(d.digest(self.data["parent"]),d.PILOT_HASH)
        for j,r in zip(self.data["pilot"],self.data["parent"],strict=True):
            self.assertEqual(j["pool"],"screen")
            o = original[r["problem"]]
            self.assertEqual(o["parents"][r["source"]],r["job_id"])
            self.assertEqual(o["request"]["messages"][0]["content"],render_prompt(d.sft.problem(r["problem"])))
            self.assertEqual(r["request"] | {"messages":o["request"]["messages"]},o["request"])
            d.sc.audit_job(o,IDENTITY)

    def test_metadata_only_and_fallback(self):
        lengths = {j["problem"]:j["optimal"] for j in reversed(self.a)}
        chosen,notes = d.select(lengths)
        self.assertFalse(notes)
        self.assertEqual(chosen,[r["problem"] for r in self.data["selection"]["selected"]])
        self.assertEqual(chosen,d.select(dict(sorted(lengths.items())))[0])
        self.assertEqual(Counter(min(12,max(6,lengths[p])) for p in chosen),{6:3,8:3,10:3,12:1})
        self.assertEqual(len(set(chosen)),10)
        other = {k:v for k,v in lengths.items() if v<12}
        alt,notes = d.select(other)
        self.assertEqual(len(set(alt)),10)
        self.assertEqual(other[notes[0]["problem"]],10)

    def test_body_caps_and_ids(self):
        low = {r["job_id"]:r for r in self.data["pilot"]+self.a}
        self.assertEqual(len(set(low)|{r["job_id"] for r in self.b}),180)
        self.assertEqual(Counter(j["source"] for j in self.b),dict.fromkeys(d.CONDITIONS,10))
        for high in self.b:
            old = low[high["baseline_id"]]
            for key in ("problem","structural","candidate_id","fingerprint","source"):
                self.assertEqual(high[key],old[key])
            self.assertEqual(old["request"]["max_tokens"],8192)
            body = high["request"]
            self.assertEqual(body,old["request"]|{"max_tokens":16384})
            self.assertEqual(body,d.r1.payload(body["messages"][0]["content"],16384))
            self.assertEqual(pilot.maximum(body)-pilot.maximum(old["request"]),d.r1.cost(0,8192))
        self.assertEqual({k:d.digest(v) for k,v in self.data["batches"].items()},d.FROZEN)

    def test_stages_transitions_and_failures(self):
        for stage,n in zip([*d.STAGES,"all"],[5,45,3,27,0,0],strict=True):
            projection = self.run_stage(stage)
            self.assertEqual(projection["remaining"],n)
        files = list(self.out.glob("mock.*.jsonl"))
        rows = [r for path in files for r in pilot.read_rows(path)]
        self.assertEqual(len(rows),80)
        self.assertEqual({r["job_id"] for r in rows},{r["job_id"] for r in self.a+self.b})
        self.assertEqual(sum(D(r["ledger_usd"]) for r in rows),D(projection["historical"]))
        self.assertFalse(list(self.root.rglob("sft.jsonl")))
        self.assertFalse(list(self.root.rglob("live*")))
        report = self.out/"control-50-budget-30"
        records = pilot.read_rows(report/"observations.jsonl")
        self.assertEqual(len(records),180)
        self.assertTrue(all(r["run_id"].startswith(("synthetic","mock")) for r in records))
        self.assertTrue(any(r[dr.STRICT]["status"]!=r[dr.FORMAT]["status"] for r in records))
        errors = [r[dr.FORMAT] for r in records if r[dr.FORMAT]["status"] in d.sft.FAIL]
        self.assertTrue(any("Missing preconditions" in x["independent_check"].get("reason","") for x in errors))
        self.assertTrue(any(x["independent_check"].get("unmet") for x in errors))
        summary = json.loads((report/"summary.json").read_text())["policies"][dr.FORMAT]
        for source in d.CONDITIONS:
            m = summary["pairs"]["B 8192 vs 16384 "+source]
            self.assertEqual(m["matched"],10)
            for a in dr.TYPES[:3]:
                for b in dr.TYPES[:3]:
                    self.assertEqual(m["table"][a][b],1)
            self.assertEqual(m["table"]["other"]["other"],1)
        self.assertEqual(summary["pairs"]["A 8192 original vs R-Sw"]["matched"],50)
        self.assertEqual(self.run_stage("control-smoke",Mock(side_effect=AssertionError))["remaining"],0)

    def test_budget_first_and_partial(self):
        self.run_stage("budget-smoke")
        folder = self.out/"control-0-budget-3"
        summary = json.loads((folder/"summary.json").read_text())["policies"][dr.FORMAT]
        self.assertEqual(summary["pairs"]["B 8192 vs 16384 original"]["missing"],10)
        self.assertEqual(summary["pairs"]["B 8192 vs 16384 R-Sw"]["missing"],9)
        self.assertEqual(summary["groups"]["A 8192 original"]["completed"],0)
        self.assertEqual(self.run_stage("all")["remaining"],77)

    def test_missing_errors_and_unresolved(self):
        m = dr.matrix(dict(enumerate(["truncated"]*5)),dict(enumerate(
            ["illegal_action","unparseable_output","missing","api_error","valid"])))
        self.assertEqual(m["table"]["truncated"],dict(valid=1,incorrect=1,missing=1,other=2,truncated=0))
        self.assertEqual((m["substantive"],m["missing"],m["excluded_errors"]),(3,1,1))

    def test_budget_and_timeout(self):
        post = Mock(side_effect=TimeoutError)
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            self.run_stage("budget",post,D(".70"))
        post.assert_not_called()
        with self.assertRaisesRegex(ValueError,"Review"):
            d.execute("mock","control-smoke",workers=1,root=self.root,inputs=self.data,transport=post)
        with self.assertRaisesRegex(ValueError,"Review"):
            self.run_stage("budget",post)
        post.assert_called_once()
        r, = pilot.read_rows(self.out/"mock.sft-4d-control.jsonl")
        self.assertEqual(D(r["ledger_usd"]),pilot.maximum(self.a[0]["request"]))

    def test_interruption_and_reservations(self):
        barrier = threading.Barrier(4,timeout=5)
        def stop(body):
            barrier.wait()
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_stage("budget",stop)
        pending = pilot.read_rows(self.out/"mock.pending")
        self.assertEqual([D(r["reserved_usd"]) for r in pending],[pilot.maximum(j["request"]) for j in self.b[:4]])
        with self.assertRaisesRegex(ValueError,"Unresolved"):
            self.run_stage("control")

    def test_tamper_and_wrong_provider(self):
        self.run_stage("control-smoke")
        path = self.root/"day4d/control.json"
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError,"Frozen"):
            self.run_stage("control")
        def wrong(body):
            return 200,dict(model=d.r1.MODEL,provider="other"),"fake"
        self.assertEqual(d.sc.planner_attempt(self.a[0],IDENTITY,wrong)["status"],"malformed_response")
