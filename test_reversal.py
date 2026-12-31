"""Day 4E regression checks, including synthetic transport failures."""
import contextlib
from dataclasses import replace
from decimal import Decimal as D
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
from threading import Barrier
import unittest
from historical_fixture import historical_ledger
from unittest.mock import Mock,patch

import ablate_4108 as a
import attacker
from blocksworld import validate
import extraction
import pilot
from prompts import IDENTITY,inverse
import reversal as v
import sft


class Reversals(unittest.TestCase):
    p = sft.problem(v.DISCOVERY[0])

    @historical_ledger()
    def test_history(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(v,"OUT",Path(tmp)),contextlib.redirect_stdout(io.StringIO()):
            summary = v.audit()
        self.assertFalse(summary["excluded"])
        self.assertEqual(summary["count"],560)
        self.assertEqual(summary["labels"]["complete_argument_reversal"],2)
        self.assertEqual(summary["labels"]["partial_argument_reversal"],2)
        errors = {r["problem"]:r for r in summary["errors"] if r["candidate"]==v.CID}
        self.assertEqual(set(errors),set(v.DISCOVERY))
        for p,n in zip(v.DISCOVERY,[0,2]):
            r = errors[p]
            self.assertEqual((r["already"],r["newly"],r["reversed_optimal"]),(n,1,True))
            self.assertEqual(r["label"],"complete_argument_reversal")
        self.assertTrue(any(g["same_initial"] and g["problems"]==list(v.DISCOVERY)
                            for g in summary["repeated"]["canonical"]))

    def test_partial_original_illegal(self):
        p = sft.problem(v.DISCOVERY[1])
        out = v.analyze(p,"unsatisfied_goal",[("pick-up","c")])
        self.assertEqual(out["label"],"partial_argument_reversal")
        self.assertEqual(out["newly"],0)
        out = v.analyze(p,"valid",v.solve(p))
        self.assertTrue(out["original_optimal"])
        self.assertEqual(out["label"],"valid_original_goal")
        out = v.analyze(p,"illegal_action",[("put-down","a")])
        self.assertEqual(out["label"],"illegal_action")
        self.assertIsNone(out["reversed_fraction"])
        self.assertEqual(v.analyze(p,"truncated",v.PREFERRED)["label"],"truncated")

    def test_already_mixed_empty(self):
        p = replace(self.p,goal=frozenset([("on","d","a"),("clear","d")]))
        out = v.analyze(p,"unsatisfied_goal",v.PREFERRED)
        self.assertTrue(out["all_initial"])
        self.assertEqual(out["newly"],0)
        self.assertEqual(out["reversed_length"],0)
        self.assertEqual(out["other_goals"],[("clear","d")])
        p = replace(p,goal=frozenset([("clear","d")]))
        out = v.analyze(p,"unsatisfied_goal",v.PREFERRED)
        self.assertEqual(out["label"],"reversal_not_applicable")
        self.assertIsNone(out["reversed_fraction"])
        self.assertIsNone(out["reachable"])

    def test_unreachable_and_overlap(self):
        p = replace(self.p,goal=frozenset([("on","a","c"),("on","c","a")]))
        out = v.analyze(p,"unsatisfied_goal",v.PREFERRED)
        self.assertFalse(out["reachable"])
        self.assertFalse(out["discriminating"])
        self.assertEqual(out["label"],"reversal_not_applicable")
        p = replace(p,goal=p.goal|{("on","d","b")})
        out = v.analyze(p,"unsatisfied_goal",v.PREFERRED)
        self.assertEqual(len(out["overlap"]),2)
        self.assertFalse(out["all_reversed"])
        self.assertEqual(out["label"],"other_unsatisfied_goal")

    def test_mapping_controls(self):
        maps = a.mappings()
        changed = [{k for k in m if k!=m[k]} for m in maps.values()]
        self.assertEqual(changed,[set(),set(IDENTITY),{"on"},set(IDENTITY)-{"on"},set("abcde"),set(a.RULES)])
        for m in maps.values():
            self.assertEqual(len(inverse(m)),14)
            self.assertTrue(all(m[k] in (k,maps["full-4108"][k]) for k in m))
        with self.assertRaises(ValueError):
            attacker.validated(dict(mapping=maps["on-only"],status="valid"))
        with self.assertRaises(ValueError):
            inverse(maps["on-only"]|{"on":"stack"})

    def test_cases(self):
        rows = a.cases()
        self.assertEqual(rows,a.cases())
        self.assertEqual([r["problem"] for r in rows],[f"generated_basic/instance-{i}" for i in (123,413,99,376,178,310,70,61)])
        self.assertEqual(len({r["structural"] for r in rows}),7)
        self.assertEqual(rows[0]["structural"],rows[6]["structural"])
        self.assertEqual(rows[0]["reverse_structure"],rows[6]["reverse_structure"])
        self.assertEqual(len({str(r["initial"]) for r in rows[:4]}),1)
        self.assertEqual(len({str(r["goal"]) for r in rows[:4]}),4)
        self.assertEqual([r["repeat_reversed"] for r in rows],[True,True]+[False]*6)
        self.assertEqual(rows[4]["goal"],rows[5]["goal"])
        self.assertNotEqual(rows[4]["reverse_shortest"],rows[5]["reverse_shortest"])
        with (sft.OUT/"real/split.csv").open() as f:
            held = {r["structural"] for r in a.csv.DictReader(f) if r["pool"]=="held"}
        self.assertIn(a.structure(v.reversed_problem(sft.problem(v.DISCOVERY[1]))),held)
        for r in rows:
            self.assertFalse(held & {r["structural"],r["reverse_structure"]})
            for key in ("shortest","reverse_shortest"):
                self.assertTrue(r[key])

    def test_synthetic_behaviors(self):
        jobs = a.design()["jobs"]
        m = IDENTITY
        for case,pattern,expected in [(123,"V","valid_original_goal"),(123,"R","complete_argument_reversal"),
            (99,"H","partial_argument_reversal"),(99,"S","other_unsatisfied_goal"),(123,"O","other_unsatisfied_goal"),
            (123,"I","illegal_action"),(123,"T","truncated"),(123,"X","unparseable"),(123,"E","api_error")]:
            j = next(j for j in jobs if j["source"]=="original" and j["problem"].endswith(f"-{case}"))
            row = json.loads(pilot.encode(a.fake(j,m,pattern)))
            p = sft.problem(j["problem"])
            result = extraction.compare(row,p,m)[extraction.FORMAT]
            self.assertEqual(v.analyze(p,result["status"],result["canonical_plan"])["label"],expected,pattern)
            if pattern=="O":
                self.assertTrue(("on","b","c") in validate(p,result["canonical_plan"]).states[-1])


class Execution(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root/"day4e/mock"
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        for target in ("socket.socket","openrouter_r1.live_transport"):
            self.enterContext(patch(target,side_effect=AssertionError))

    def simulate(self,stage,post=None,cap=None,n=4):
        return a.run("mock",stage,cap,n,root=self.root,transport=post)

    def test_design(self):
        data = a.design()
        jobs = data["jobs"]
        self.assertEqual(a.digest(data),"f7ab4b6b2b0eeb624391703535653908eee97df3e0822f6d6216c9a8557d1118")
        for j in jobs:
            self.assertEqual(j["request"]["max_tokens"],16384)
            self.assertEqual(pilot.maximum(j["request"]),a.r1.cost(pilot.bounds(j["request"])[1],16384))
        for case in data["cases"]:
            for cond in data["maps"]:
                trials = [j for j in jobs if j["problem"]==case["problem"] and j["source"]==cond]
                self.assertEqual([j["repetition"] for j in trials],[1,2,3])
                self.assertEqual(len({pilot.encode(j["request"]) for j in trials}),1)
                self.assertEqual(len({j["job_id"] for j in trials}),3)

    def test_resume(self):
        def checks():
            return {p:sha256(p.read_bytes()).hexdigest() for p in pilot.RESULTS.rglob("*")
                    if p.is_file() and "day4e" not in p.parts}
        before = checks()
        for stage,inc in zip([*a.STAGES,"full"],[6,30,36,72,0],strict=True):
            self.assertEqual(self.simulate(stage)["remaining"],inc)
        self.simulate("full",Mock(side_effect=AssertionError),n=1)
        rows = pilot.read_rows(self.out/"mock.sft-4e.jsonl")
        self.assertEqual(len(rows),144)
        self.assertEqual(len({r["job_id"] for r in rows}),144)
        self.assertEqual(len({r["run_id"] for r in rows}),1)
        self.assertFalse(list(self.root.rglob("sft.jsonl")))
        self.assertFalse(list(self.root.rglob("live*")))
        self.assertEqual(before,checks())

    def test_budget_review(self):
        post = Mock(side_effect=TimeoutError)
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            self.simulate("smoke",post,D(".20"))
        post.assert_not_called()
        for _ in range(2):
            with self.assertRaisesRegex(ValueError,"Review"):
                self.simulate("smoke",post,n=1)
        post.assert_called_once()
        r, = pilot.read_rows(self.out/"mock.sft-4e.jsonl")
        self.assertEqual(r["ledger_usd"],r["reserved_usd"])

    def test_interruption(self):
        gate=Barrier(4,timeout=5)
        def interrupt(body):
            gate.wait()
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.simulate("smoke",interrupt)
        rows = pilot.read_rows(self.out/"mock.pending")
        self.assertEqual(len(rows),4)
        self.assertTrue(all(D(r["reserved_usd"])==pilot.maximum(r["request"]) for r in rows))
        with self.assertRaisesRegex(ValueError,"Unresolved"):
            self.simulate("full")
