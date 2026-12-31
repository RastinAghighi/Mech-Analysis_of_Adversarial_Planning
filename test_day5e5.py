"""Day 5E.5. All settlements and transports run on disposable copies."""
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import test_day5e4 as legacy
from reward_availability import D, incident, pilot, r1
import reward_availability as e


class Successive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design,cls.records = e.freeze()
        cls.jobs = cls.design["jobs"]

    def setUp(self):
        source = pilot.RESULTS
        legacy.Recovery.setUp(self)
        e.reconcile(self.root)
        # Reconstruct the same immutable incident even after later journal appends.
        prefix = (source/incident.JOURNAL).read_bytes().splitlines(keepends=True)[:24]
        self.log.write_bytes(b"".join(prefix))
        archive = source/"day5e4/settlements/024.json"
        if archive.exists() and archive.with_suffix(".pending").exists():
            self.ck.write_bytes(json.loads(archive.read_bytes())["checkpoint"].encode())
            self.pending.write_bytes(archive.with_suffix(".pending").read_bytes())
        else:
            for path in [self.ck,self.pending]:
                path.write_bytes((source/path.name).read_bytes())
        for path,pin in [
                (self.log,"fe313913a0b753d0041915e2ff1e145b044ab732a1cc31ed79be937b1c34601d"),
                (self.ck,"da62e9be4865b6fd7ed4c407c1cc3bf20dd296e05f9b6e0ec746a969118a6ccc"),
                (self.pending,"6bb829168ccfbd328d9748ec39e0f738e4a53a48aa1b2b6733ee61d5bb89b404")]:
            self.assertEqual(sha256(path.read_bytes()).hexdigest(),pin)
        self.prefix = self.log.read_bytes()
        self.pin = None
        self.called = []
        self.path = self.folder/"settlements/024.json"

    def approve_copy(self):
        self.assertEqual(self.root,pilot.RESULTS)
        proposal = e.review_proposal(self.root,self.pin)
        pin = incident.fingerprint(proposal)
        self.assertEqual(e.settle_review(self.root,approved_sha256=pin,receipt_pin=self.pin),proposal)
        self.pin = pin
        return proposal

    def resume(self,anomaly=False,stage="pilot"):
        def synthetic(body):
            i = next(i for i,j in enumerate(self.jobs,1) if j["request"]==body)
            self.called.append(i)
            j = self.jobs[i-1]
            status,data,uid = r1.mock_response(e.sft.problem(j["problem"]),j["mapping"],0,body,0)
            data["id"] = "mock-"+j["job_id"]
            if anomaly:
                u = data["usage"]
                u["completion_tokens_details"]["reasoning_tokens"] = u["completion_tokens"]+17
            return status,data,uid
        with patch.object(e,"reviewed_transport",return_value=synthetic):
            return e.execute("live",stage,D("9.50" if stage=="pilot" else "15"),1,
                             incident.RUN+"/"+stage,root=self.root,receipt_pin=self.pin)["new"]

    def test_new_review(self):
        rows = pilot.read_rows(self.log)
        self.assertEqual(incident.check(self.root,rows,self.design)["ledger_usd"],"8.818027072")
        with self.assertRaisesRegex(ValueError,"19 g05-3: reasoning_exceeds_completion"):
            self.resume()
        self.assertEqual(self.called,[])
        self.assertTrue(self.pending.exists())
        r = rows[18]
        self.assertEqual((r["finish_reason"],len(r["raw_answer"])),("stop",121))
        self.assertEqual(e.reviewed_answer(r)[e.extraction.FORMAT]["status"],"valid")
        self.assertIsNone(e.ra.reward(r["status"]))
        self.assertEqual(r["ledger_usd"],r["reserved_usd"])

    def test_two_and_normal_extension(self):
        data = self.approve_copy()
        self.assertEqual(data["settled"],[17,18,21,20,19,22,23,24])
        self.assertEqual(data["ledger_usd"],"9.009141872")
        self.assertEqual([d["attempt"] for d in data["decisions"]],[19])
        self.assertEqual(self.resume(),1)
        self.assertEqual(self.resume(),0)
        self.assertEqual(self.called,[25])
        self.assertTrue(self.log.read_bytes().startswith(self.prefix))
        links = pilot.read_rows(self.root/"day5e/live/pilot/rewards.jsonl")
        self.assertEqual([x["reward"] for x in links][8:16],[0,None,2,None,0,0,None,0])

    def test_other_failures_block_settlement(self):
        r = pilot.read_rows(self.log)[18]
        for change in [dict(returned_model="other"),dict(serving_provider="other"),
                       dict(reported_usd="0.07"),dict(raw_answer=None),dict(finish_reason=None),
                       dict(usage=dict(r["usage"],total_tokens=123)),dict(accounting_anomaly="other"),
                       dict(ledger_usd="0.0255189")]:
            with self.subTest(fields=list(change)),self.assertRaises(ValueError):
                e.reviewed_answer(dict(r,**change))
        self.assertTrue(self.pending.exists())

    def test_three_and_full_extension(self):
        self.approve_copy()
        with self.assertRaisesRegex(ValueError,"25 g06-4"):
            self.resume(anomaly=True)
        pin = self.pin
        self.assertEqual(self.approve_copy()["previous"],pin)
        self.assertEqual(self.resume(),0)
        self.assertEqual(self.resume(stage="full"),70)
        self.assertEqual(self.resume(stage="full"),0)
        self.assertEqual(self.called,list(range(25,96)))
        self.assertTrue(self.log.read_bytes().startswith(self.prefix))
        self.path.write_bytes(self.path.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError,"Changed settlement"):
            self.resume(stage="full")

    def test_forgery_and_unknown(self):
        with self.assertRaisesRegex(ValueError,"Unapproved"):
            e.settle_review(self.root,approved_sha256="0"*64)
        self.assertTrue(self.pending.exists())
        data = self.approve_copy()
        with self.assertRaises(ValueError):
            e.settle_review(self.root,approved_sha256=self.pin,receipt_pin=self.pin)
        with self.assertRaisesRegex(ValueError,"receipt pin"):
            self.pin = None
            self.resume()
        data["decisions"][0]["attempt"] = 20
        self.path.write_bytes(incident.receipt(data))
        self.pin = incident.fingerprint(data)
        with self.assertRaisesRegex(ValueError,"Changed settlement"):
            self.resume()
        self.assertFalse(self.called)

    def test_duplicate_and_prefix(self):
        self.approve_copy()
        lines = self.prefix.splitlines(keepends=True)
        lines[16] = b" "+lines[16]
        self.log.write_bytes(b"".join(lines))
        with self.assertRaisesRegex(ValueError,"Changed settlement"):
            self.resume()
        self.log.write_bytes(self.prefix)
        for ext in (".json",".pending"):
            self.path.with_name("025"+ext).write_bytes(self.path.with_suffix(ext).read_bytes())
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            self.resume()

    def test_interrupted(self):
        with patch.object(Path,"rename",side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                self.approve_copy()
        self.assertTrue(self.pending.exists())
        with self.assertRaises(ValueError):
            self.resume()
        self.approve_copy()
        self.assertEqual(self.resume(),1)

    def test_unmatched(self):
        self.pending.write_bytes(b"".join(self.pending.read_bytes().splitlines(True)[:-1]))
        for check in (self.resume, self.approve_copy):
            with self.assertRaisesRegex(ValueError,"Unmatched"):
                check()
        self.assertTrue(self.pending.exists())
        self.assertFalse(self.called)
