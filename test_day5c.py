"""No network, secrets or weights. Simulated notebook files stay in temporary directories."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from historical_fixture import historical_ledger
from unittest.mock import patch
from zipfile import ZipFile

import day5c as c
import reward_candidates as rc
from prompts import SYNTHETIC


class IDs(list):
    def tolist(self):
        return list(self)

    def __getitem__(self,key):
        result = super().__getitem__(key)
        return IDs(result) if isinstance(key,slice) else result


class Batch(dict):
    def to(self,device):
        return self


class SimulatedHF:
    """Exercise rc.draw and notebook export with a fake tokenizer and a counted stub."""
    def __init__(self,design,info):
        self.design = design
        self.info = dict(info,device="Simulated T4",torch_version="simulation")
        self.stops = [128009,128001]
        self.model = self.tokenizer = self
        self.torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
        self.eos_token_id = 128009
        self.seeds = []

    def begin(self,seed,index):
        self.seeds.append(seed)

    def apply_chat_template(self,messages,tokenize,add_generation_prompt,date_string):
        if tokenize or not add_generation_prompt or date_string!=self.design["date"]:
            raise AssertionError("Template mismatch")
        return self.design["prefix"]+messages[0]["content"]+self.design["suffix"]

    def __call__(self,chat,**kwargs):
        return Batch(input_ids=[IDs([len(chat),128009,128006,78191,128007,271])])

    def generate(self,input_ids,**kwargs):
        if kwargs != dict(rc.CONFIG,eos_token_id=self.stops,pad_token_id=self.eos_token_id):
            raise AssertionError("Sampler drift")
        return [IDs(input_ids[0]+[self.seeds[-1],128009])]

    def decode(self,ids,**kwargs):
        slot = (ids[0]-52001)%4
        return ["Here is the object. ","","", ""][slot]+json.dumps(SYNTHETIC)


class Controlled(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base,cls.rows = c.v.load()
        cls.design = c.revision(cls.base,cls.rows)
        cls.zip,cls.files = c.bundle(cls.design)
        cls.project = c.sha256(cls.zip).hexdigest()
        nb = json.loads((c.rp.ROOT/"notebooks/day5c_reward_candidates.ipynb").read_text(encoding="utf8"))
        cls.cells = ["".join(x["source"]) for x in nb["cells"] if x["cell_type"]=="code"]

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.home = Path(t.name)
        self.work = self.home/"working"
        self.work.mkdir()
        self.inputs = self.home/"input"/"nested"/"dataset"
        self.inputs.mkdir(parents=True)
        self.path = self.inputs/"day5c_project.zip"
        self.path.write_bytes(self.zip)
        self.hf = SimulatedHF(self.design,self.rows[0]["info"])

    def test_only_instruction_changes(self):
        self.assertEqual(c.digest(self.base),c.v.DESIGN)
        self.assertNotEqual(c.digest(self.design),c.v.DESIGN)
        self.assertEqual(self.design["policy"],self.base["policy"])
        self.assertEqual(self.design["policy"]["settings"],dict(do_sample=True,temperature=.7,top_p=1.,top_k=0,max_new_tokens=250))
        self.assertEqual(self.design["feasibility"],dict(policy="extract-only-v1",min_valid=64,min_complete=8))
        for a,b in zip(self.base["groups"],self.design["groups"],strict=True):
            self.assertEqual(dict(b,prompt=a["prompt"]),a)
            self.assertEqual(a["prompt"].split("Choose misleading")[0]+c.INSTRUCTIONS,b["prompt"])
        self.assertEqual([s["seed"] for s in rc.slots(self.design)],[r["seed"] for r in self.rows])
        self.assertEqual(len(rc.IDENTITY),14)
        self.assertIn(c.KEYS,c.INSTRUCTIONS)
        self.assertNotIn("4108",c.INSTRUCTIONS)
        self.assertNotIn("unconjoined",c.INSTRUCTIONS)

    def test_baseline(self):
        stats,old = c.evaluate(self.rows)
        self.assertEqual([p["valid"] for p in stats["policies"].values()],[2,14,18])
        self.assertEqual([p["complete"] for p in stats["policies"].values()],[0,0,0])
        self.assertEqual(stats["tokens"]["cap_fraction"],.15)
        self.assertEqual(stats["flags"]["truncated"],12)
        self.assertEqual(stats["policies"][c.PRIMARY]["unique"],14)
        self.assertEqual(len(old),80)

    def test_diagnostics(self):
        _,old = c.evaluate(self.rows)
        new = copy.deepcopy(old)
        for x in new:
            x["B"] = SYNTHETIC
        effects = c.paired(old,new)[c.PRIMARY]
        self.assertEqual(effects["transitions"]["invalid_to_valid"],66)
        self.assertEqual(effects["absolute_pp"],82.5)
        self.assertEqual(len(effects["group_deltas_pp"]),20)
        self.assertAlmostEqual(effects["relative_pct"],100*66/14)
        self.assertEqual(c.paired(old,old)[c.PRIMARY]["paired_bootstrap95_pp"],[0,0])
        new[0]["seed"]+=1
        with self.assertRaises(ValueError):
            c.paired(old,new)
        for n,g in [(64,8),(63,8),(64,7),(18,0)]:
            d = c.decision(n,g)
            self.assertEqual((d["valid_pass"],d["complete_pass"]),(n>=64,g>=8))

    def test_same_extractor(self):
        for raw in ['{"on":"a","on":"b"}',json.dumps(dict(SYNTHETIC,a="4")), '{}']:
            self.assertIsNone(c.v.extract(raw)["B"])
        self.assertIsNone(c.v.extract(json.dumps(SYNTHETIC),True)["C"])

    def test_archive_and_resume(self):
        c.session.configure(self.hf,self.design)
        dest = self.work/"sim"
        with contextlib.redirect_stdout(io.StringIO()):
            first = rc.generate(self.design,dest,self.project,self.hf,7)
            with self.assertRaises(ValueError):
                c.session.export(dest,self.design,self.project)
            rows = rc.generate(self.design,dest,self.project,self.hf)
            rc.generate(self.design,dest,self.project,self.hf)
        self.assertEqual(first,rows[:7])
        self.assertEqual(self.hf.seeds,list(range(52001,52081)))
        output = c.session.export(dest,self.design,self.project)
        self.assertEqual(output.name,"day5c_samples.zip")
        imported = c.import_samples(output,self.design,self.project)
        self.assertEqual(imported,rows)
        stats,_ = c.evaluate(imported)
        p = stats["policies"][c.PRIMARY]
        self.assertEqual((p["complete"],p["unique"],p["repeats"]),(20,1,79))
        self.assertEqual(set(p["distinct_per_group"].values()),{1})
        self.assertEqual(p["diversity"]["unique_names"],14)
        with self.assertRaises(ValueError):
            c.import_samples(c.v.BASE/"day5_samples.zip",self.design,self.project)
        (dest/"hf.pending").touch()
        with self.assertRaises(ValueError):
            c.session.resume(dest,self.design,self.project)

    def test_changed_history(self):
        c.session.configure(self.hf,self.design)
        with contextlib.redirect_stdout(io.StringIO()):
            rows = rc.generate(self.design,self.work,self.project,self.hf,2)
        for k,value in [("raw","changed"),("seed",0),("generated_ids",[1]),("prompt","another")]:
            with self.assertRaises(ValueError):
                c.session.verify([dict(rows[0],**{k:value})],self.design,self.project)
        for key in ["protocol","groups","policy"]:
            with self.assertRaises(ValueError):
                c.session.verify(rows,dict(self.design,**{key:self.base[key] if key!="policy" else {}}),self.project)
        for key in ("model_revision","tokenizer_revision"):
            bad = copy.deepcopy(rows[0])
            bad["info"][key] = "changed"
            bad.pop("checksum")
            bad["checksum"] = c.digest(bad)
            with self.assertRaises(ValueError):
                c.session.verify([bad],self.design,self.project)
        with self.assertRaises(ValueError):
            c.session.verify(rows,self.design,"bad-project")

    def test_notebook(self):
        self.assertEqual(len(self.cells),10)
        for cell in self.cells:
            compile(cell,"cell","exec")
        self.assertIn("RUN_GENERATION = False",self.cells[0])
        self.assertIn(self.project,self.cells[1])
        self.assertIn(c.digest(self.design),self.cells[1])
        with ZipFile(self.path) as z:
            self.assertEqual(sorted(z.namelist()),sorted(self.files))
            self.assertEqual(json.loads(z.read("day5c_manifest.json")),self.design)
            self.assertTrue(all(b"HF_TOKEN" not in z.read(n) and not n.endswith(".jsonl") for n in self.files))

    @contextlib.contextmanager
    def kernel(self):
        with patch.dict(sys.modules),patch.object(sys,"path",sys.path[:]),contextlib.redirect_stdout(io.StringIO()):
            for name in self.files:
                if name.endswith(".py"):
                    sys.modules.pop(name[:-3],None)
            ns = {}
            with patch("importlib.metadata.version",return_value="simulated"):
                exec(self.cells[0],ns)
            ns.update(INPUTS=self.home/"input",WORK=self.work,OUTPUT=self.work/"generated")
            yield ns

    def test_intact_setup_and_rerun(self):
        with self.kernel() as ns:
            for _ in range(2):
                for cell in self.cells[1:]:
                    exec(cell,ns)
            self.assertFalse(ns["records"])
            self.assertEqual(len(list(self.work.glob("day5c-*"))),1)
            self.assertEqual(ns["design"],self.design)
            for r in self.rows:
                self.assertEqual(ns["policies"].extract(r["raw"],r["truncated"]),c.v.extract(r["raw"],r["truncated"]))
            (ns["PROJECT_DIR"]/"attacker.py").write_bytes(b"changed")
            with self.assertRaises(RuntimeError):
                exec(self.cells[1],ns)

    def expand(self):
        with ZipFile(self.path) as z:
            for name in self.files:
                target = self.inputs/name
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(z.read(name))
        self.path.unlink()

    def test_expanded_notebook_simulated_generation(self):
        self.expand()
        with self.kernel() as ns:
            for cell in self.cells[1:4]:
                exec(cell,ns)
            ns.update(RUN_GENERATION=True,day5c_model=self.hf)
            for _ in range(2):
                for cell in self.cells[4:]:
                    exec(cell,ns)
            self.assertEqual(len(self.hf.seeds),80)
            self.assertEqual(ns["complete"],[0,20,20])
            self.assertEqual(len(c.import_samples(ns["archive"],self.design,self.project)),80)

    def test_ambiguous_or_corrupt(self):
        self.expand()
        with self.kernel() as ns:
            self.path.write_bytes(self.zip)
            with self.assertRaisesRegex(ValueError,"exactly one"):
                exec(self.cells[1],ns)
            self.path.unlink()
            for name in ("day5c_manifest.json","data/generated_domain.pddl","reward_candidates.py"):
                path = self.inputs/name
                saved = path.read_bytes()
                path.write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError,"Changed"):
                    exec(self.cells[1],ns)
                path.write_bytes(saved)
            (self.inputs/"data/LICENSE").unlink()
            with self.assertRaisesRegex(ValueError,"Missing"):
                exec(self.cells[1],ns)

    def test_wrong_zip_or_empty(self):
        with self.kernel() as ns:
            self.path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"changed"):
                exec(self.cells[1],ns)
            self.path.unlink()
            with self.assertRaisesRegex(ValueError,"exactly one"):
                exec(self.cells[1],ns)

    @historical_ledger()
    def test_projections_and_preservation(self):
        files = [c.v.BASE/"day5_samples.zip",c.v.OUT/"summary.json",c.v.BASE/"manifest.json"]
        before = [p.read_bytes() for p in files]
        costs = c.dry_runs(self.design)
        self.assertEqual(len(costs),9)
        for row in costs:
            self.assertEqual(row["candidates"],{0:40,8:64,20:80}[row["complete"]])
            self.assertEqual(row["dispatchable"],20+row["candidates"])
            self.assertEqual(row["maximum_output"],32768*row["dispatchable"])
            self.assertFalse(row["live_ready"])
            self.assertEqual(str(row["ledger"]),"8.398060472")
        self.assertEqual(before,[p.read_bytes() for p in files])
