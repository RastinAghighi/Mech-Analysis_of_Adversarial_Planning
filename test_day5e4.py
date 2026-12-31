"""Recovery tests use writable copies of immutable evidence. No real transport."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import reward_availability as e
from reward_availability import D, incident, pilot, rp, r1


class Recovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design,cls.records = e.freeze()
        cls.jobs = cls.design["jobs"]

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.folder = self.root/"day5e4"
        self.arc = self.folder/"evidence"
        shutil.copytree(pilot.RESULTS/"day5e4/evidence",self.arc,copy_function=shutil.copyfile)
        for path in list(self.arc.glob("live*.jsonl"))+[self.arc/incident.CHECKPOINT,
                self.arc/"day5e/manifest.json",self.arc/incident.PENDING]:
            target = self.root/path.relative_to(self.arc)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
        self.pending = self.root/incident.PENDING
        self.log = self.root/incident.JOURNAL
        self.ck = self.root/incident.CHECKPOINT
        self.original = self.log.read_bytes()
        self.enterContext(patch.object(e,"freeze",return_value=(self.design,self.records)))
        self.enterContext(patch.object(r1,"live_transport",side_effect=AssertionError))
        self.enterContext(patch.object(pilot,"RESULTS",self.root))

    def test_preserve_answer(self):
        for i,excess in [(13,251),(15,17)]:
            j = self.jobs[i-1]
            p = e.sft.problem(j["problem"])
            for stop,text,status in [("stop",rp.render_plan(rp.mock_planner.solve(p),j["mapping"]),"valid"),
                                     ("stop",rp.render_plan([("put-down","a")],j["mapping"]),"illegal_action"),
                                     ("length","partial","truncated"),("stop",None,"empty_answer")]:
                code,data,uid = r1.mock_response(p,j["mapping"],0,j["request"],0)
                item = data["choices"][0]
                item["finish_reason"] = stop
                item["message"]["content"] = text
                u = data["usage"]
                u["completion_tokens_details"]["reasoning_tokens"] = u["completion_tokens"]+excess
                result = rp.deepseek.attempt(p,j["mapping"],j["request"],lambda _:(code,data,uid),
                                             router_account=r1.account)
                self.assertEqual(result["raw_answer"],text)
                self.assertEqual(result["finish_reason"],stop)
                self.assertEqual(result["answer_status"],status)
                self.assertEqual(result["accounting_anomaly"],"reasoning_exceeds_completion")
                self.assertEqual(result["completion_id"],data["id"])
                self.assertEqual(result["reported_usd"],D(str(u["cost"])))
                self.assertIsNone(e.ra.reward(result["status"]))
                self.assertNotIn("MOCK_PRIVATE_TRACE",pilot.encode(result))
                reserve = pilot.maximum(j["request"])
                self.assertEqual(r1.charge(result,reserve),(reserve,True))

    def test_exact_and_repeat(self):
        marker = self.pending.read_bytes()
        receipt = e.reconcile(self.root)
        self.assertEqual(len(receipt["settlements"]),11)
        self.assertEqual(receipt["g04"]["rewards"],[0,None,2,None])
        self.assertIsNone(receipt["g04"]["advantages"])
        self.assertEqual(receipt["ledger_usd"],"8.818027072")
        self.assertFalse(self.pending.exists())
        self.assertEqual(marker,(self.folder/"retired.pending").read_bytes())
        self.assertEqual(marker,(self.arc/"live.pending").read_bytes())
        self.assertEqual(self.original,self.log.read_bytes())
        self.assertEqual(self.ck.read_bytes(),(self.arc/incident.CHECKPOINT).read_bytes())
        before = (self.folder/"reconciliation.json").stat().st_mtime_ns
        self.assertEqual(e.reconcile(self.root),receipt)
        self.assertEqual(before,(self.folder/"reconciliation.json").stat().st_mtime_ns)
        self.assertEqual([r["attempt"] for r in pilot.read_rows(self.log) if r["review"]],[13,15])

    def test_interrupted(self):
        with patch.object(Path,"rename",side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                e.reconcile(self.root)
        self.assertTrue(self.pending.exists())
        self.assertTrue((self.folder/"reconciliation.json").exists())
        with self.assertRaises(ValueError):
            e.execute("dry-run","pilot",root=self.root)
        self.assertEqual(e.reconcile(self.root)["outstanding"],0)

    def test_changed_evidence(self):
        for path in (self.pending,self.ck,self.log,self.arc/incident.PENDING,
                     self.arc/incident.CHECKPOINT,self.arc/incident.JOURNAL,self.arc/"SHA256.json",
                     self.root/"day5e/manifest.json",self.root/"live.jsonl"):
            original = path.read_bytes()
            path.write_bytes(original+b" ")
            with self.assertRaises(ValueError):
                e.reconcile(self.root)
            self.assertTrue(self.pending.exists())
            path.write_bytes(original)
        e.reconcile(self.root)
        for path in (self.folder/"retired.pending",self.folder/"reconciliation.json"):
            original = path.read_bytes()
            path.write_bytes(original+b" ")
            with self.assertRaises(ValueError):
                e.reconcile(self.root)
            path.write_bytes(original)
        self.pending.write_bytes(b"new incident")
        with self.assertRaises(ValueError):
            e.reconcile(self.root)
        self.assertEqual(self.pending.read_bytes(),b"new incident")

    def test_unmatched(self):
        events = pilot.read_rows(self.pending)
        rows = pilot.read_rows(self.log)
        for bad in (events[:-1],events+[events[-1]],events[1:]):
            with self.assertRaises(ValueError):
                incident.pairs(bad,rows)
        self.pending.write_bytes(b"".join(self.pending.read_bytes().splitlines(True)[:-1]))
        with self.assertRaises(ValueError):
            e.reconcile(self.root)
        self.assertTrue(self.pending.exists())

    def simulate(self,stage):
        # Exercise the live-format journal on this temporary root only, replacing
        # the complete transport factory before entering the stage.
        self.assertEqual(self.log.parent,pilot.RESULTS)
        dispatched = []
        def synthetic(body):
            index = next(k for k,j in enumerate(self.jobs) if j["request"]==body)
            dispatched.append(index+1)
            j = self.jobs[index]
            code,data,uid = r1.mock_response(e.sft.problem(j["problem"]),j["mapping"],0,body,0)
            data["id"] = "test-only-"+j["job_id"]
            return code,data,uid
        with patch.object(e,"reviewed_transport",return_value=synthetic):
            result = e.execute("live",stage,D("9.96" if stage=="pilot" else "15.51"),4,
                               incident.RUN+"/"+stage,root=self.root)
        self.assertEqual(result["new"],len(dispatched))
        return sorted(dispatched)

    def test_extension(self):
        evidence = e.reconcile(self.root)
        self.assertEqual(self.simulate("pilot"),list(range(17,26)))
        rows = pilot.read_rows(self.log)
        self.assertEqual((rows[16]["candidate_id"],rows[24]["candidate_id"]),("g05-1","g06-4"))
        self.assertEqual(self.simulate("pilot"),[])
        self.assertEqual(e.reconcile(self.root),evidence)
        links = pilot.read_rows(self.root/"day5e/live/pilot/rewards.jsonl")
        g = [x for x in links if x["group"]=="g04"]
        self.assertEqual([x["reward"] for x in g],[0,None,2,None])
        self.assertEqual([x["advantage"] for x in g],[None]*4)
        self.assertEqual(self.simulate("full"),list(range(26,96)))
        self.assertEqual(self.simulate("full"),[])
        self.assertTrue(self.log.read_bytes().startswith(self.original))
        self.assertEqual(e.reconcile(self.root),evidence)

    def test_future_review_or_duplicate(self):
        e.reconcile(self.root)
        self.simulate("pilot")
        saved = self.log.read_bytes().splitlines(True)
        for i,change in [(16,dict(review=True)),(16,dict(completion_id=incident.AFFECTED[13][1])),
                         (16,dict(status="malformed_response")),(12,dict(review=False))]:
            lines = saved[:]
            lines[i]=(pilot.encode(json.loads(lines[i])|change)+"\n").encode()
            self.log.write_bytes(b"".join(lines))
            # Even an updated checkpoint cannot authorize a new incident.
            meta = json.loads(self.ck.read_bytes())
            meta["journal_digest"] = e.digest(pilot.read_rows(self.log))
            self.ck.write_text(pilot.encode(meta))
            with self.assertRaises(ValueError):
                e.reconcile(self.root)
