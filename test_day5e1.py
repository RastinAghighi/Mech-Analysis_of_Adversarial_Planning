"""Local route fixtures only. Never construct a real transport."""
from copy import deepcopy
from http.client import IncompleteRead
import json
import tempfile
from pathlib import Path
import unittest
from historical_fixture import historical_ledger
from unittest.mock import Mock, patch

import reward_availability as e
from reward_availability import D, r1, pilot, rp


class Route(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest,cls.records = e.freeze()
        cls.jobs = cls.manifest["jobs"]
        cls.snapshot = json.loads(e.EVIDENCE.read_bytes())

    def setUp(self):
        self.j = self.jobs[0]
        self.body = self.j["request"]
        self.p = e.sft.problem(self.j["problem"])
        self.transport = self.enterContext(patch.object(r1,"live_transport",side_effect=AssertionError))

    def test_scoped_limit(self):
        for n in (8192,16384):
            self.assertEqual(r1.payload("x",n),r1.payload("x",32768,reward=True)|dict(max_tokens=n))
        for n in (0,-1,True,1.5,None,32768,32769,"32768"):
            with self.assertRaises(ValueError):
                r1.payload("x",n)
        for n in (16384,32769,32768.0,False,"32768"):
            with self.assertRaises(ValueError):
                r1.payload("x",n,reward=True)
        with self.assertRaises(ValueError):
            r1.payload("x",32768,"other",reward=True)
        with self.assertRaises(ValueError):
            r1.payload("x"*131073,32768,reward=True)

    def test_identity_and_context(self):
        self.assertEqual(self.manifest,json.loads((e.OUT/"manifest.json").read_bytes()))
        self.assertEqual(max(pilot.bounds(j["request"])[1] for j in self.jobs),2167)
        for j in self.jobs:
            b = j["request"]
            self.assertEqual(b,r1.payload(b["messages"][0]["content"],16384)|dict(max_tokens=32768))
            self.assertLessEqual(pilot.bounds(b)[1]+32768,163840)
            self.assertEqual(b["provider"]["only"],["deepinfra"])
            self.assertIs(b["provider"]["allow_fallbacks"],False)

    def test_evidence(self):
        e.verify_evidence()
        for endpoint in self.snapshot["endpoints"]:
            if endpoint["service_tier"] is None:
                self.assertEqual(D(endpoint["pricing"]["completion"])*1000000,D("2.15"))
                self.assertEqual(D(endpoint["pricing"]["prompt"])*1000000,D("0.50"))
        for bad in ({},None,{"model":None},self.snapshot|dict(endpoints=[])):
            with self.assertRaises(ValueError):
                r1.check_metadata(bad)
        for k,val in [("model_id","alias"),("provider_name","Other"),("max_completion_tokens",16384),
                      ("context_length",16384),("supported_parameters",["top_p"]),("pricing",{}),
                      ("pricing",{"prompt":"0.00000051","completion":"0.00000215"}),
                      ("pricing",{"prompt":"0.0000005","completion":"2.15"}),
                      ("pricing",{"prompt":"0.0000005","completion":"0.00000215","request":"0.01"})]:
            fake = deepcopy(self.snapshot)
            fake["endpoints"][1][k] = val
            with self.assertRaises(ValueError):
                r1.check_metadata(fake)
        with patch.object(e,"EVIDENCE_PIN","wrong"):
            with self.assertRaises(ValueError):
                e.verify_evidence()

    @historical_ledger()
    def test_dry_run(self):
        with tempfile.TemporaryDirectory() as root, patch.object(e,"freeze",return_value=(self.manifest,self.records)):
            original = e.v.save_json
            with patch.object(e.v,"save_json",side_effect=lambda p,x:original(Path(root)/p.name,x)):
                for stage,n in e.STAGES.items():
                    x = e.execute("dry-run",stage,root=pilot.RESULTS)
                    self.assertEqual(x["remaining"]["upper_tokens"],n*32768)
                    self.assertFalse(x["live_ready"])
        self.transport.assert_not_called()

    def test_reviewed_transport_gate(self):
        approval = "live-"+e.PIN[:16]+"/smoke"
        with self.assertRaises(ValueError):
            e.reviewed_transport(self.jobs[:25],approval)
        with self.assertRaises(ValueError):
            e.reviewed_transport(self.jobs[:5])
        self.transport.assert_not_called()
        self.transport.side_effect = None
        e.reviewed_transport(self.jobs[:5],approval,1200)
        self.transport.assert_called_once_with(reward=True,timeout=1200)
        changed = deepcopy(self.jobs[:5])
        changed[0]["request"]["stream"] = True
        with self.assertRaises(ValueError):
            e.reviewed_transport(changed,approval)

    def response(self):
        return r1.mock_response(self.p,self.j["mapping"],0,self.body,0)[1]

    def attempt(self,data):
        return rp.deepseek.attempt(self.p,self.j["mapping"],self.body,
                                   lambda body:(200,data,"mock"),router_account=r1.account)

    def test_full_cost(self):
        for end,status in [("length","truncated"),("stop","valid")]:
            x = self.response()
            x["choices"][0]["finish_reason"] = end
            u = x["usage"]
            u.update(completion_tokens=32768,total_tokens=33168,cost=float(r1.cost(400,32768)))
            u["completion_tokens_details"]["reasoning_tokens"]=32600
            row = self.attempt(x)
            self.assertEqual(row["status"],status)
            self.assertTrue(e.verified(row|dict(request=self.body)))
            self.assertNotIn("MOCK_PRIVATE_TRACE",pilot.encode(row))
            self.assertEqual(r1.charge(row,pilot.maximum(self.body)),(D("0.0706512"),False))

    def test_malformed(self):
        for key,value in [("provider","other"),("provider",None),("id"," "),("model","other"),
                          ("usage",None),("error",{}),("choices",[])]:
            self.assertIn(self.attempt(self.response()|{key:value})["status"],e.sft.ERROR)
        for key,value in [("total_tokens",None),("total_tokens",1),("completion_tokens",True),
                          ("cost",None),("completion_tokens_details",{"reasoning_tokens":601}),
                          ("completion_tokens_details",{"reasoning_tokens":-1}),("reasoning_tokens",3)]:
            x = self.response()
            x["usage"][key] = value
            self.assertIn(self.attempt(x)["status"],e.sft.ERROR)
        for change in (dict(error={}),dict(finish_reason="bad")):
            x = self.response()
            x["choices"][0].update(change)
            self.assertIn(self.attempt(x)["status"],e.sft.ERROR)
        x = self.response()
        x["choices"][0]["message"]["content"]="<think>private</think>"
        self.assertIsNone(self.attempt(x)["raw_answer"])
        x["choices"][0]["message"]["content"]=""
        self.assertEqual(self.attempt(x)["status"],"empty_answer")
        x["usage"]["cost"]=0.05
        self.assertEqual(r1.charge(self.attempt(x),pilot.maximum(self.body)),(D("0.05"),True))

    def test_interruption(self):
        for error in (TimeoutError(),IncompleteRead(b"partial")):
            call = Mock(side_effect=error)
            row = rp.deepseek.attempt(self.p,self.j["mapping"],self.body,call,router_account=r1.account)
            self.assertEqual(row["status"],"api_error")
            self.assertEqual(r1.charge(row,D(".08")),(D(".08"),True))
            call.assert_called_once()
        conn = Mock()
        conn.getresponse.return_value.read.return_value=b"{bad"
        conn.getresponse.return_value.getheader.return_value=None
        self.assertIsNone(rp.deepseek._exchange(conn,self.body,"synthetic")[1])

    def test_exact_stage_budget(self):
        exact = e.BASE+sum(pilot.maximum(j["request"]) for j in self.jobs[:5])
        with tempfile.TemporaryDirectory() as root, patch.object(e,"freeze",return_value=(self.manifest,self.records)):
            with self.assertRaises(ValueError):
                e.execute("mock","smoke",budget=exact-D(".000000001"),root=Path(root))
            self.assertEqual(e.execute("mock","smoke",budget=exact,root=Path(root))["new"],5)
