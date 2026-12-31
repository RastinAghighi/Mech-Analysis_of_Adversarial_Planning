"""Day 5E offline verification on fixed inputs and temporary synthetic journals."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import reward_availability as e
from reward_availability import D, pilot, rp, ra, report, r1, extraction


class Availability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.records = e.freeze()
        cls.jobs = cls.m["jobs"]

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.folder = self.root/"day5e/mock"
        self.log = self.folder/"mock.reward-5e.jsonl"
        stack.enter_context(patch.object(e,"freeze",return_value=(self.m,self.records)))
        stack.enter_context(patch.object(e,"historical",return_value=e.historical()))

    def run_stage(self,stage="smoke",**kw):
        return e.execute("mock",stage,root=self.root,**kw)

    def test_historical(self):
        self.assertEqual(e.sha256((e.d.OUT/"day5d_samples.zip").read_bytes()).hexdigest(),e.ARCHIVE)
        self.assertEqual(len(self.records),76)
        self.assertEqual(sum(len(x["actions"]) for x in self.records.values()),3657)
        self.assertEqual(sum(D(x["ledger_usd"]) for _,x in ra.past()),e.BASE)
        self.assertEqual(len(e.historical()[0]),704)
        for t in self.records.values():
            self.assertEqual(t["checksum"],e.digest({k:v for k,v in t.items() if k!="checksum"}))

    def test_design(self):
        self.assertEqual(e.digest(self.m),e.PIN)
        self.assertEqual([j["group"] for j in self.jobs[::5]],[f"g{i:02}" for i in range(1,21) if i!=3])
        self.assertEqual([x["sample"] for x in self.jobs],list(range(5))*19)
        self.assertEqual(len({x["problem"] for x in self.jobs}),19)
        for j in self.jobs:
            body = j["request"]
            self.assertFalse(body["provider"]["allow_fallbacks"])
            self.assertEqual(body["max_tokens"],32768)
            self.assertEqual(body["provider"]["only"],["deepinfra"])
            self.assertEqual(e.inverse(j["mapping"])[j["mapping"]["stack"]],"stack")
            self.assertEqual(body["messages"][0]["content"],e.render_prompt(e.sft.problem(j["problem"]),j["mapping"]))

    def test_live_guard(self):
        with patch.object(r1,"live_transport",side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,"Live blocked"):
                e.reviewed_transport(self.jobs)
            with self.assertRaises(ValueError):
                r1.payload("offline",32768)

    def test_classification(self):
        j = self.jobs[1]
        for pattern,status in zip("VIUTXPE",("valid","illegal_action","unsatisfied_goal","truncated",
                                               "unparseable_output","unparseable_output","api_error")):
            row = json.loads(pilot.encode(dict(j,**rp.simulate(j,pattern))))
            self.assertEqual(row["status"],status)
            self.assertEqual(ra.replay(row,j["mapping"])[extraction.FORMAT]["status"],"valid" if pattern=="P" else status)
        for status in e.sft.ERROR|e.sft.OTHER:
            self.assertIsNone(ra.reward(status))
        p = e.sft.problem(j["problem"])
        plan = rp.mock_planner.solve(p)
        cycle = [plan[0]]
        name,*args = plan[0]
        cycle.append(tuple(["put-down" if name=="pick-up" else "stack"]+args))
        text = rp.render_plan(cycle+plan,j["mapping"])
        self.assertEqual(ra.reward(extraction.extract(p,text,j["mapping"])["status"]),0)
        def blank(body):
            code,data,uid = r1.mock_response(p,j["mapping"],0,body,0)
            data["choices"][0]["message"]["content"] = ""
            return code,data,uid
        self.assertEqual(rp.deepseek.attempt(p,j["mapping"],j["request"],blank,router_account=r1.account)["status"],"empty_answer")

    def test_advantages(self):
        for n in range(5):
            x = report.group([2]*n+[0]*(4-n))
            self.assertEqual(x["composition"],report.LABELS[n])
            self.assertAlmostEqual(sum(x["advantages"]),0)
            self.assertEqual(x["informative"],0<n<4)
            self.assertEqual(x["positive"],n if n<4 else 0)
            self.assertEqual(x["negative"],4-n if n else 0)
        self.assertEqual(report.group([0,0,2,0])["advantages"][2],1.5/(.75**.5+1e-8))
        x = report.group([0,None,2,2])
        self.assertTrue(x["possible"])
        self.assertFalse(x["informative"])
        self.assertIsNone(x["advantages"])

    def test_matched_and_decisions(self):
        self.assertEqual([report.attribution(*pair) for pair in [(0,2),(0,0),(2,2),(2,0),(None,0),(2,None)]],list("ABCDEE"))
        for n,r,s,name in [(5,5,5,"interim"),(19,14,5,"insufficiently resolved"),(19,15,5,"green"),
                            (19,19,1,"yellow"),(19,19,4,"yellow"),(19,15,0,"red")]:
            self.assertEqual(report.decision(n,r,s,15)["guideline"],name)
        self.assertTrue(report.decision(19,19,0,14)["weak_controls"])

    def test_staged(self):
        for stage,n,workers in [("smoke",5,1),("pilot",20,4),("full",70,4),("full",0,4)]:
            self.assertEqual(self.run_stage(stage,workers=workers)["new"],n)
        rows = pilot.read_rows(self.log)
        self.assertEqual(len(set(r["completion_id"] for r in rows)),95)
        # Independent one-pass replay of the same synthetic responses.
        flat = []
        for i,j in enumerate(self.jobs):
            pattern = ["VVIVU","VVVVV","VIUIU","VIVVV","VIUIV","VVTVV","IVPVU","TVXVV"][i//5%8][i%5]
            result = rp.simulate(j,pattern)
            entry = dict(j,attempt=i+1,mode="mock",run_id=rows[0]["run_id"],reserved_usd=pilot.maximum(j["request"]))
            flat.append(json.loads(pilot.encode(pilot.settle(entry,result,i+1,True))))
        summary = json.loads((self.folder/"full/summary.json").read_bytes())
        other = report.summarize(flat,self.records,extraction.FORMAT)[0]
        self.assertEqual({k:summary[k] for k in other},other)
        self.assertEqual(summary["attacked"]["n"],76)
        self.assertEqual(summary["counts"]["informative"],9)
        self.assertEqual(summary["informative_bounds"],[9,13])
        self.assertEqual(summary["attacked"]["positive_bounds"],[28/76,32/76])
        self.assertEqual(summary["informative_resolved"]["denominator"],15)
        self.assertEqual(sum(summary["matched"].values()),76)
        links = pilot.read_rows(self.folder/"full/rewards.jsonl")
        self.assertEqual(len(links),76)
        for x in links:
            self.assertEqual(x["trajectory_sha256"],self.records[x["candidate"]]["checksum"])
        for key in ("difficulty","heatmap","distribution","outcomes"):
            svg = self.folder/f"full/{key}.svg"
            ElementTree.parse(svg)
            self.assertIn("SYNTHETIC MOCK",svg.read_text())
        self.assertIn("unresolved",(self.folder/"full/heatmap.svg").read_text())

    def test_costs(self):
        for n in (5,25,95):
            x = e.projection(self.jobs[:n],0,e.BASE,e.historical()[1])
            self.assertEqual(x["upper"],sum(pilot.maximum(j["request"]) for j in self.jobs[:n]))
            self.assertGreaterEqual(x["minimum_budget"],x["maximum_total"])
            self.assertEqual(x["upper_tokens"],n*32768)
        with self.assertRaises(ValueError):
            self.run_stage(budget=D("8.5"))
        self.assertFalse(self.log.exists())
        for stage in ("pilot","full"):
            with self.assertRaises(ValueError):
                self.run_stage(stage)
        with self.assertRaises(ValueError):
            self.run_stage(workers=2)
        self.run_stage()
        with self.assertRaises(ValueError):
            self.run_stage("pilot",workers=4,budget=D("9"))
        self.assertEqual(len(pilot.read_rows(self.log)),5)

    def test_corruption(self):
        self.run_stage()
        clean = self.log.read_bytes()
        self.log.write_bytes(clean[:-2])
        with self.assertRaises(ValueError):
            self.run_stage()
        self.log.write_bytes(clean)
        rows = pilot.read_rows(self.log)
        rows[0]["mapping"]["a"]="bad"
        self.log.write_text("".join(pilot.encode(r)+"\n" for r in rows))
        with self.assertRaises(ValueError):
            self.run_stage()
        self.log.write_bytes(clean)
        (self.root/"day5e/manifest.json").write_text("{}")
        with self.assertRaises(ValueError):
            self.run_stage()

    def test_incidents(self):
        for i,change in enumerate([dict(serving_provider="unknown"),dict(returned_model="wrong"),
                                   dict(finish_reason="length"),dict(completion_id=None),dict(reported_usd=None)]):
            root = self.root/str(i)
            with self.assertRaises(ValueError):
                e.execute("mock","smoke",root=root,fixture=lambda j:rp.simulate(j,"V")|change)
            first, = pilot.read_rows(root/"day5e/mock/mock.reward-5e.jsonl")
            self.assertTrue(first["review"])
            self.assertGreaterEqual(D(first["ledger_usd"]),D(first["reserved_usd"]))
        with self.assertRaises(ValueError):
            self.run_stage(fixture=lambda j:rp.simulate(j,"V")|dict(completion_id="same"))
        self.assertEqual(len(pilot.read_rows(self.log)),2)

    def test_ambiguous(self):
        with self.assertRaises(ValueError):
            self.run_stage(fixture=lambda j:rp.simulate(j,"E"))
        row, = pilot.read_rows(self.log)
        self.assertEqual(row["ledger_usd"],row["reserved_usd"])
        self.assertTrue((self.folder/"mock.pending").exists())
        with self.assertRaises(ValueError):
            self.run_stage()
        self.assertEqual(len(pilot.read_rows(self.log)),1)
