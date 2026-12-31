"""Offline Day 5A regression tests. No credentials or model imports."""
import ast
from contextlib import redirect_stdout
from decimal import Decimal as D
import inspect
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from historical_fixture import historical_ledger
from zipfile import ZipFile

import reward_candidates as rc
import reward_analysis as ra
import reward_pilot as rp
import pilot
from prompts import SYNTHETIC, inverse


class Parser(unittest.TestCase):
    def test_serialization(self):
        for raw in (repr(SYNTHETIC),json.dumps(SYNTHETIC)," ```json\n"+json.dumps(SYNTHETIC)+"\n``` "):
            m = rc.parse(raw)["mapping"]
            self.assertEqual(m,SYNTHETIC)
            self.assertEqual(inverse(m)["arc"],"on")

    def test_invalid(self):
        for m in [dict(SYNTHETIC,on=v) for v in ("on",1,[],None,"settle","", "1a","a b","a.b","α")]+[
                dict(SYNTHETIC,x="z"),{k:v for k,v in SYNTHETIC.items() if k!="on"}]:
            with self.subTest(mapping=m):
                self.assertIsNone(rc.parse(json.dumps(m))["mapping"])
        self.assertIn("truncated",rc.parse(json.dumps(SYNTHETIC),True)["reasons"])

    def test_duplicate_keys(self):
        for s in [repr(SYNTHETIC),json.dumps(SYNTHETIC)]:
            self.assertIn("duplicate key 'on'",rc.parse('{"on":"foo",'+s[1:])["reasons"])

    def test_unsafe(self):
        for s in ["",None,"Here: "+repr(SYNTHETIC),repr(SYNTHETIC)+" thanks",
                  "{'a':f()}","{'a': 'x' 'y'}","{**dict()}","{'a': 'x'*1000000000}",
                  "[]","{"+'['*5000+"}"]:
            self.assertIsNone(rc.parse(s)["mapping"])

    def test_case(self):
        result = rc.parse(repr(dict(SYNTHETIC,on="SETTLE")))
        self.assertTrue(result["mapping"])
        self.assertTrue(result["case_collisions"])


class Metrics(unittest.TestCase):
    def test_unresolved(self):
        for s in ra.sft.ERROR|ra.sft.OTHER|{"invalid_attacker","missing","unknown"}:
            self.assertIsNone(ra.reward(s))
        self.assertEqual([ra.reward(k) for k in ("valid","illegal_action","unsatisfied_goal")],[0,2,2])
        self.assertIsNone(ra.measures([])["cost_per_informative"])

    def test_advantages(self):
        for n in range(5):
            v = [0]*(4-n)+[2]*n
            g = ra.group(v)
            a = g["advantages"]
            self.assertEqual(a["mean"],n/2)
            self.assertAlmostEqual(a["variance"],n*(4-n)/4)
            self.assertEqual(a["signal"],0<n<4)
            self.assertEqual(g["category"],"informative" if 0<n<4 else "all_zero" if n==0 else "all_positive")
            for x,y in zip(v,a["standardized"]):
                self.assertAlmostEqual(y,(x-n/2)/(a["sd"]+1e-8))
            self.assertAlmostEqual(sum(a["standardized"]),0)
            self.assertEqual(len(set(a["standardized"])),len(set(v)))

    def test_partial(self):
        g = ra.group([2,0,None,None])
        self.assertEqual(g["category"],"incomplete")
        self.assertTrue(g["partial_variation"])
        self.assertIsNone(g["advantages"])
        self.assertFalse(ra.group([None]*4)["partial_variation"])


class Pilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = ra.design()
        cls.box = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.box.cleanup)
        cls.root = Path(cls.box.name)
        cls.project = rp.bundle(cls.design,cls.root)
        with redirect_stdout(io.StringIO()):
            cls.samples = rc.generate(cls.design,cls.root,cls.project,count=20)

    def test_population(self):
        pop = ra.partition()
        seen = {r["problem"] for _,r in ra.past()}
        pool = sorted(k for k,r in pop.items() if r["pool"]=="screen" and k not in seen)
        self.assertEqual(len(pool),366)
        self.assertEqual(random.Random(42).sample(pool,20),[g["problem"] for g in self.design["groups"]])
        blocked = {r["structural"] for r in pop.values() if r["pool"]!="screen"}
        self.assertFalse(blocked & {g["structure"] for g in self.design["groups"]})
        self.assertEqual(rc.digest(self.design),"c1442000ea1620c5886fcc784af2c44bd1e32b2f0cd79a52b61d6f55b24f8daa")
        self.assertEqual(len({s["seed"] for s in rc.slots(self.design)}),80)

    @historical_ledger()
    def test_history(self):
        self.assertEqual(len(list(ra.past())),704)
        self.assertEqual(pilot.ledger(pilot.RESULTS,"live","live.day5a")[1:],(D("8.398060472"),False))
        self.assertNotEqual(ra.OUT,ra.sft.OUT)
        self.assertEqual(str(ra.sft.THRESHOLD),"3/5")
        self.assertEqual(ra.sft.score(["illegal_action"]*2+["valid"]*3)["decision"],"definitely_below")
        self.assertEqual(ra.sft.score(["illegal_action"]*3+["valid"]*2)["decision"],"qualified")

    def test_resume_and_duplicates(self):
        with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            root = Path(d)
            first = rc.generate(self.design,root,self.project,count=7)
            rest = rc.generate(self.design,root,self.project,count=20)
            self.assertEqual(rest[:7],first)
            self.assertEqual(rest,self.samples)
            self.assertEqual(len({s["candidate_id"] for s in rest}),20)
            self.assertEqual(rc.statistics(rest[4:8])["mapping_repeats"],3)
            self.assertEqual(rc.statistics(rest[8:12])["raw_repeats"],1)
            self.assertIsNone(rest[15]["validation"]["mapping"])
            (root/"mock.pending").touch()
            with self.assertRaises(ValueError):
                rc.generate(self.design,root,self.project,count=21)

    def test_atomic_draw(self):
        from unittest.mock import MagicMock
        from contextlib import nullcontext
        hf = MagicMock()
        hf.stops = [999]
        hf.torch.inference_mode.return_value = nullcontext()
        hf.tokenizer.return_value.to.return_value = {"input_ids":[MagicMock()]}
        hf.tokenizer.return_value.to.return_value["input_ids"][0].tolist.return_value = [5]
        hf.model.generate.return_value[0][1:].tolist.return_value = [12,999]
        hf.tokenizer.decode.return_value = repr(SYNTHETIC)
        result = rc.draw(hf,self.samples[0])
        self.assertEqual(result["generated_ids"],[12,999])
        hf.model.generate.assert_called_once()
        self.assertEqual(hf.model.generate.call_args.kwargs["max_new_tokens"],250)

    def test_bundle_and_notebook(self):
        notebook = json.loads((rp.ROOT/"notebooks/day5_reward_candidates.ipynb").read_text(encoding="utf8"))
        code = ""
        for cell in notebook["cells"]:
            if cell["cell_type"]=="code":
                source = "".join(cell["source"])
                ast.parse(source)
                compile(source,"notebook","exec")
                code += source
                self.assertEqual(cell["outputs"],[])
        self.assertIn(self.project,code)
        self.assertIn(inspect.getsource(rp.unpack),code)
        self.assertIn("RUN_GENERATION = False",code)
        self.assertNotIn("OPENROUTER",code)
        with tempfile.TemporaryDirectory() as d:
            target = rp.unpack(self.root,Path(d),self.project)
            self.assertTrue((target/"data/generated_domain.pddl").exists())
            self.assertEqual(set(rp.FILES),{p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()})
            self.assertEqual(json.loads((target/"manifest.json").read_text()),self.design)
            self.assertFalse(any("live." in p or ".env" in p for p in rp.FILES))
            with self.assertRaisesRegex(ValueError,"digest"):
                rp.unpack(self.root,Path(d),"bad")
            with ZipFile(Path(d)/"day5_project.zip","w") as z:
                z.writestr("../bad","x")
            with self.assertRaisesRegex(ValueError,"Missing"):
                rp.unpack(Path(d),Path(d),"bad")

    def test_jobs(self):
        jobs = rp.jobs("r1",self.samples)
        self.assertEqual(len(jobs),24)
        self.assertEqual(jobs[:5],rp.jobs("r1",self.samples[:4]))
        self.assertEqual(len({j["job_id"] for j in jobs}),24)
        self.assertEqual(len({rc.digest(j["request"]) for j in jobs[6:10]}),1)
        self.assertEqual(len({j["problem"] for j in jobs[:5]}),1)
        self.assertNotIn("g04-4",[j["candidate_id"] for j in jobs])
        with self.assertRaises(ValueError):
            rp.jobs("r1",self.samples[:3]+self.samples[7:8])
        for planner in ("flash","pro"):
            alt = rp.jobs(planner,self.samples)
            self.assertEqual([j["mapping"] for j in jobs],[j["mapping"] for j in alt])
            self.assertFalse({j["job_id"] for j in jobs}&{j["job_id"] for j in alt})

    @historical_ledger()
    def test_budget(self):
        for k,price in zip(rp.MODELS,["2.15","1.20","3.96"]):
            jobs = rp.jobs(k,self.samples[:4])
            b = jobs[0]["request"]
            self.assertEqual(b["max_tokens"],32768)
            self.assertEqual(rp.price(k,0,32768),D(price)*32768/1000000)
            self.assertGreater(pilot.maximum(b),pilot.maximum(dict(b,max_tokens=16384)))
            self.assertEqual(rp.forecast(k,"smoke",self.design,jobs)["upper_additional"],
                             sum(pilot.maximum(j["request"]) for j in jobs))
            if k=="r1":
                self.assertFalse(b["provider"]["allow_fallbacks"])
                self.assertEqual(b["provider"]["only"],["deepinfra"])

    def test_interrupted_and_concurrent_budget(self):
        jobs = rp.jobs("r1",self.samples[:4])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows,n = rp.dispatch(root,"r1",self.design,jobs,4,pilot.maximum(jobs[0]["request"]))
            self.assertEqual(n,1)
            self.assertLessEqual(D(rows[0]["ledger_usd"]),D(rows[0]["reserved_usd"]))
            self.assertEqual(rp.dispatch(root,"r1",self.design,jobs,4,D(2))[1],4)
            self.assertEqual(rp.dispatch(root,"r1",self.design,jobs,4,D(2))[1],0)
            with self.assertRaises(ValueError):
                rp.dispatch(root,"r1",self.design,jobs+[jobs[0]],5,D(2))
            path = root/"mock.reward.jsonl"
            path.write_bytes(path.read_bytes()+b"{}")
            with self.assertRaises(ValueError):
                rp.dispatch(root,"r1",self.design,jobs,4,D(2))

    def test_incidents(self):
        jobs = rp.jobs("r1",self.samples[:4])
        for failure in (lambda j:rp.simulate(j,"E"),lambda j:1/0):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                with self.assertRaises((ValueError,ZeroDivisionError)):
                    rp.dispatch(root,"r1",self.design,jobs,1,D(1),failure)
                with self.assertRaises(ValueError):
                    rp.dispatch(root,"r1",self.design,jobs,1,D(1))

    def test_duplicates_and_changed_mapping(self):
        jobs = rp.jobs("r1",self.samples[:4])
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                rp.dispatch(Path(d),"r1",self.design,jobs+[jobs[0]],1,D(2))
        changed = dict(self.samples[0],seed=999)
        with self.assertRaises(ValueError):
            rc.check([changed],self.design,"mock",self.project)

    def test_missing_and_control(self):
        jobs = rp.jobs("r1",self.samples[:4])
        empty = ra.report(self.samples[:4],jobs,[],"format-v1")
        self.assertEqual(empty["groups"][0]["rewards"],[None]*4)
        self.assertIsNone(empty["overall"]["mean_reward"])
        self.assertIsNone(empty["control_success"]["informative_rate"])
        self.assertEqual(empty["overall"]["categories"]["incomplete"]["count"],1)

    def test_isolation(self):
        with self.assertRaisesRegex(ValueError,"Live disabled"):
            rp.run("live")
        with self.assertRaises(ValueError):
            rp.run(planner="v3.2")
        with self.assertRaises(ValueError):
            rc.check(self.samples,self.design,"hf",self.project)
        with self.assertRaises(ValueError):
            rc.check(self.samples[::-1],self.design,"mock",self.project)

    @historical_ledger()
    def test_nested_demo(self):
        with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            for stage,n in zip(("smoke","pilot","full","full"),(5,19,75,0)):
                summary = rp.run("mock",stage,workers=4,folder=Path(d))
                self.assertEqual(summary["new"],n)
            self.assertEqual(summary["complete"],14)
            self.assertEqual(summary["informative"],8)
            self.assertEqual(summary["partial_variation"],4)
            self.assertEqual(summary["original_accuracy"],.85)
            result = json.loads(next(Path(d).rglob("full.json")).read_text())
            self.assertEqual(result["format-v1"]["control_success"]["scheduled"],17)
            self.assertLess(result["strict-v1"]["overall"]["complete"],14)
            self.assertEqual(result["format-v1"]["groups"][3]["statuses"][3],"invalid_attacker")
