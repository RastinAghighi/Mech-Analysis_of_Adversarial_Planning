"""Day 5E.6 recovery on isolated incident copies only."""
import json
import unittest
from unittest.mock import patch

import reward_availability as e
from reward_availability import D, incident, pilot, r1
import test_day5e5 as legacy


PIN = "76f3b595915c27e53bbda88e2fa29e1129775ae91edbbd055ff9a9e92fc51128"


class Adjudication(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design,cls.records = e.freeze()
        cls.jobs = cls.design["jobs"]

    def setUp(self):
        legacy.Successive.setUp(self)
        self.pin = PIN
        self.first = self.folder/"reconciliation.json"
        self.first_bytes = self.first.read_bytes()
        self.marker = self.pending.read_bytes()
        self.stage = self.root/"day5e/live/pilot"

    def test_recovery(self):
        with self.assertRaises(ValueError):
            e.recover_second(self.root,"0"*64)
        self.assertEqual(self.pending.read_bytes(),self.marker)
        data = e.recover_second(self.root,PIN)
        self.assertEqual(data["ledger_usd"],"9.009141872")
        decision, = data["decisions"]
        self.assertEqual((decision["attempt"],decision["strict_v1"],decision["format_v1"],decision["reward"]),
                         (19,"unparseable_output","valid",0))
        self.assertFalse(self.pending.exists())
        self.assertEqual(self.path.with_suffix(".pending").read_bytes(),self.marker)
        stamp = self.path.stat().st_mtime_ns
        self.assertEqual(e.recover_second(self.root,PIN),data)
        self.assertEqual(stamp,self.path.stat().st_mtime_ns)
        self.assertEqual(self.first.read_bytes(),self.first_bytes)
        self.assertEqual(self.log.read_bytes(),self.prefix)
        self.assertEqual(pilot.read_rows(self.log)[18]["status"],"malformed_response")
        self.path.write_bytes(self.path.read_bytes().replace(b'"reward": 0',b'"reward": 2'))
        with self.assertRaises(ValueError):
            e.recover_second(self.root,PIN)

    def test_continuation(self):
        e.recover_second(self.root,PIN)
        self.assertEqual(self.jobs[24]["candidate_id"],"g06-4")
        resume = legacy.Successive.resume
        self.assertEqual(resume(self),1)
        self.assertEqual(resume(self),0)
        self.assertEqual(self.called,[25])
        links = pilot.read_rows(self.stage/"rewards.jsonl")
        self.assertEqual([x["reward"] for x in links][8:16],[0,None,2,None,0,0,0,0])
        summary = json.loads((self.stage/"summary.json").read_bytes())
        self.assertEqual(summary["counts"]["all_zero"],4)
        self.assertEqual(summary["unresolved_19_sensitivity"]["counts"]["all_zero"],3)
        self.assertEqual(summary["reasoning"]["excluded_attempts"],[13,15,19])
        self.assertEqual(resume(self,stage="full"),70)
        self.assertEqual(resume(self,stage="full"),0)
        self.assertEqual(self.called,list(range(25,96)))
        self.assertTrue(self.log.read_bytes().startswith(self.prefix))
        self.assertEqual(self.first_bytes,self.first.read_bytes())

    def anomalous(self,stage="pilot",change=None):
        def transport(body):
            i = next(i for i,j in enumerate(self.jobs,1) if j["request"]==body)
            self.called.append(i)
            j = self.jobs[i-1]
            case = {26:1,27:2,28:6}.get(i,0)
            code,data,uid = r1.mock_response(e.sft.problem(j["problem"]),j["mapping"],case,body,0)
            data["id"] = "mock-"+j["job_id"]
            u = data["usage"]
            u["completion_tokens_details"]["reasoning_tokens"] = u["completion_tokens"]+373
            if change:
                change(data)
            return code,data,uid
        with patch.object(e,"reviewed_transport",return_value=transport):
            return e.execute("live",stage,D("9.50" if stage=="pilot" else "15"),4,
                             incident.RUN+"/"+stage,root=self.root,receipt_pin=PIN)["new"]

    def test_consecutive_anomalies(self):
        e.recover_second(self.root,PIN)
        self.assertEqual(self.anomalous(),1)
        self.assertEqual(self.anomalous("full"),70)
        rows = pilot.read_rows(self.log)
        self.assertEqual([r["status"] for r in rows[24:28]],
                         ["valid","illegal_action","unsatisfied_goal","unparseable_output"])
        self.assertEqual([e.ra.reward(r["status"]) for r in rows[24:28]],[0,2,2,None])
        for r in rows[24:]:
            self.assertEqual(r["ledger_usd"],r["reserved_usd"])
            self.assertEqual(r["accounting_anomaly"],"reasoning_exceeds_completion")
            self.assertEqual(r["accounting_policy"],r1.COUNTER_POLICY)
            self.assertFalse(r["review"])
        self.assertEqual(sorted(self.called),list(range(25,96)))
        self.assertTrue(self.log.read_bytes().startswith(self.prefix))
        costs = json.loads((self.stage.parent/"full/costs.json").read_bytes())
        self.assertEqual(costs["reasoning"],dict(tokens=147988,observations=21,
                         excluded_attempts=[13,15,19]+list(range(25,96))))

    def test_duplicate(self):
        e.recover_second(self.root,PIN)
        uid = pilot.read_rows(self.log)[18]["completion_id"]
        with self.assertRaisesRegex(ValueError,"duplicate"):
            self.anomalous(change=lambda d:d.update(id=uid))
        self.assertTrue(self.pending.exists())
        self.assertTrue(pilot.read_rows(self.log)[24]["review"])

    def test_bad_total(self):
        e.recover_second(self.root,PIN)
        with self.assertRaisesRegex(ValueError,"invalid_usage_totals"):
            self.anomalous(change=lambda d:d["usage"].update(total_tokens=123))
        self.assertTrue(self.pending.exists())

    def test_charge(self):
        e.recover_second(self.root,PIN)
        with self.assertRaisesRegex(ValueError,"Unresolved new review"):
            self.anomalous(change=lambda d:d["usage"].update(cost=0.05))
        self.assertTrue(self.pending.exists())
        self.assertTrue(pilot.read_rows(self.log)[24]["review"])

    def test_other_integrity_failures(self):
        r = pilot.read_rows(self.log)[18]
        r.update(status=r["answer_status"],reason=r["answer_reason"])
        self.assertTrue(e.counter_only(r))
        for change in [dict(returned_model="other"),dict(serving_provider="other"),
                       dict(raw_answer=None),dict(finish_reason="length"),dict(http_status=500),
                       dict(usage=dict(r["usage"],total_tokens=123)),dict(accounting_anomaly="other"),
                       dict(reported_usd="0.001"),dict(cost_details=dict(upstream_inference_cost=20)),
                       dict(completion_id=" ")]:
            with self.subTest(change=change):
                self.assertFalse(e.counter_only(dict(r,**change)))
