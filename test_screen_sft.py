"""Day 4C. Frozen inputs, temporary mock journals and no live dispatch."""
from collections import Counter
import contextlib
from decimal import Decimal as D
from hashlib import sha256
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

import pilot
from prompts import inverse, render_plan
import screen_sft as sc


class Screening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = sc.load()
        cls.candidates, cls.jobs, cls.flags = cls.inputs

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.folder = self.root/"day4c/mock"
        self.path = self.folder/"mock.sft-4c.jsonl"
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        for name in ("openrouter_r1.live_transport", "openrouter_r1.HTTPSConnection", "socket.socket"):
            self.enterContext(patch(name, side_effect=AssertionError))

    def simulate(self, stage="smoke", budget=None, workers=1, transport=None):
        return sc.execute("mock",stage,budget,workers,self.root,transport,self.inputs)

    def test_frozen_semantics_and_case(self):
        self.assertEqual(len(self.flags),100)
        cases = {cid[-4:] for cid,f in self.flags.items() if f["case_collision"]}
        self.assertEqual(cases,set("0002 0007 0012 0013 0014 0015 0017 0020 0029 0031 0034 0036 0040 0042".split()))
        self.assertEqual(Counter(p["kind"] for f in self.flags.values() for p in f["collisions"]),
                         {"object":4,"predicate":5,"cross":6})
        m = self.candidates["hf-5213ac94c9137883-0014"]["mapping"]
        self.assertEqual((inverse(m)["K"],inverse(m)["k"]),("a","b"))
        self.assertTrue(render_plan([("stack","a","b")],m).endswith(" K k)"))
        for change in ({"a":"k"},{"a":"a"},{"a":"two words"}):
            with self.assertRaises(ValueError):
                sc.audit_mapping(m|change)

    def test_simultaneous(self):
        self.assertEqual({cid[-4:] for cid,f in self.flags.items() if f["original_overlap"]},
                         {"0023","0024","0052"})
        m = self.candidates["hf-5213ac94c9137883-0023"]["mapping"]
        self.assertEqual(inverse(m)["b"],"a")
        self.assertEqual(render_plan([("stack","a","b")],m),f"({m['stack']} b {m['b']})")

    def test_nested_and_matched(self):
        self.assertEqual(list(sc.STAGES.values()),[10,100,500])
        self.assertEqual(len({j["job_id"] for j in self.jobs}),500)
        for i in range(0,500,10):
            group = self.jobs[i:i+10]
            self.assertEqual([j["source"] for j in group],["R-Sw"]*5+["B-Sw"]*5)
            self.assertEqual([j["problem"] for j in group[:5]], [j["problem"] for j in group[5:]])
            self.assertEqual(len({j["structural"] for j in group}),5)
        j = self.jobs[0]
        with self.assertRaisesRegex(ValueError,"Prompt"):
            sc.audit_job(j|{"request":j["request"]|{"temperature":1}},self.candidates[j["candidate_id"]]["mapping"])

    def test_staged_resume_and_replay(self):
        def old():
            return {p:sha256(p.read_bytes()).digest() for p in pilot.RESULTS.glob("live*") if p.is_file()}
        before = old()
        prefix = b""
        for stage,workers,n in [("smoke",1,10),("pilot",4,100),("full",3,500),("full",1,500)]:
            summary = self.simulate(stage,workers=workers)
            self.assertEqual(summary["completed"],n)
            self.assertTrue(self.path.read_bytes().startswith(prefix))
            prefix = self.path.read_bytes()
        with patch("sft.simulate",side_effect=AssertionError):
            self.simulate("full")
            self.assertEqual(self.simulate("smoke")["completed"],10)
        self.assertEqual(self.path.read_bytes(),prefix)
        rows = pilot.read_rows(self.path)
        self.assertEqual([r["job_id"] for r in rows],[j["job_id"] for j in self.jobs])
        self.assertEqual(len({r["run_id"] for r in rows}),1)
        self.assertEqual(sum(D(r["ledger_usd"]) for r in rows),D(".745"))
        self.assertEqual(sum(r["status"]=="truncated" for r in rows),140)
        self.assertFalse((self.folder/"full/sft.jsonl").exists())
        self.assertEqual(summary["exported"],20)
        self.assertEqual(len(pilot.read_rows(self.folder/"full/pairs.jsonl")),250)
        scores = pilot.read_rows(self.folder/"full/scores.jsonl")
        self.assertEqual(scores[0][sc.FORMAT]["confirmed"],3)
        self.assertEqual(scores[0][sc.FORMAT]["decision"],"qualified")
        self.assertGreater(scores[0][sc.FORMAT]["evaluable"],scores[0][sc.STRICT]["evaluable"])
        self.assertEqual(old(),before)

    def test_mismatch_duplicate_and_budget(self):
        post = Mock(side_effect=AssertionError)
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            self.simulate(budget=D(".18"),transport=post)
        post.assert_not_called()
        self.simulate()
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            self.simulate("pilot",D("1.5"),4,post)
        with patch.object(sc,"MANIFEST","different"),self.assertRaisesRegex(ValueError,"changed"):
            self.simulate()
        with self.path.open("ab") as f:
            f.write(self.path.read_bytes().splitlines(keepends=True)[0])
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            self.simulate()

    def test_budget_projection(self):
        with self.assertRaisesRegex(ValueError,"Missing historical"):
            sc.check_history(self.root)
        self.simulate()
        rows = pilot.read_rows(self.path)
        result = sc.forecast(self.jobs[:100],rows,D("3.446782822"),self.root)
        self.assertEqual(result["previous_experiments"],D("3.431882822"))
        self.assertEqual(result["remaining"],90)
        self.assertEqual(result["conservative"],"1.6598505")
        self.assertIsNone(result["historical_scenario"])

    def test_reserved_and_interrupted(self):
        barrier = threading.Barrier(4,timeout=5)
        observed = []
        def interrupt(body):
            barrier.wait()
            entries = pilot.read_rows(self.folder/"mock.pending")
            observed.append(sum(D(r["reserved_usd"]) for r in entries))
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.simulate(workers=4,transport=interrupt)
        reserved = sum(pilot.maximum(j["request"]) for j in self.jobs[:4])
        self.assertEqual(observed,[reserved]*4)
        with self.assertRaisesRegex(ValueError,"Unresolved"):
            self.simulate()

    def test_infrastructure_and_provider(self):
        for bad in ("provider","model","choices","absent","timeout"):
            with self.subTest(bad=bad), TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                def invalid(body):
                    if bad=="timeout":
                        raise TimeoutError
                    j = self.jobs[0]
                    p = sc.sft.problem(j["problem"])
                    code,data,uid = sc.r1.mock_response(p,self.candidates[j["candidate_id"]]["mapping"],0,body,0)
                    if bad=="absent":
                        del data["provider"]
                    else:
                        data[bad] = "unexpected"
                    return code,data,uid
                post = Mock(side_effect=invalid)
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError,"Review required"):
                        self.simulate(transport=post)
                post.assert_called_once()
                folder = self.root/"day4c/mock"
                row, = pilot.read_rows(folder/self.path.name)
                self.assertEqual(row["status"], "api_error" if bad=="timeout" else "malformed_response")
                self.assertTrue(row["review"])
                scores = pilot.read_rows(folder/"smoke/scores.jsonl")
                self.assertEqual(scores[0][sc.FORMAT]["decision"],"incomplete")
                self.assertEqual((folder/"smoke/mock-only.jsonl").read_bytes(),b"")

    def test_route_and_worker_limits(self):
        for j in self.jobs:
            body = j["request"]
            self.assertEqual(body,sc.r1.payload(body["messages"][0]["content"],8192,"deepinfra"))
        for workers in (0,5):
            with self.assertRaises(ValueError):
                self.simulate(workers=workers)
