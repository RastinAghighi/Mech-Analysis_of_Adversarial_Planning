"""Offline Day 5D checks. Torch runs CPU arithmetic on invented logits only."""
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

import torch
import day5d as d
from day5d import ds,rc,v
from test_day5c import SimulatedHF


class Toy(SimulatedHF):
    device = "cpu"
    def __init__(self,source,rows):
        super().__init__(source,rows[0]["info"])
        self.torch = torch
        self.inputs = {r["chat"]:r["input_ids"] for r in rows}
        self.parts = list(dict.fromkeys('abcdefghijklmnopqrstuvwxyz-{}":,')) + [
            "LongName","_2","1A"," abc","x,",'word"', '",','"}',"\ufffd","\u00e9","Special"]
        self.all_special_ids = [len(self.parts)-1]
        self.words = [self.parts.index(k) for k in "ABCDEFGHIJKLMN".lower()]
        self.words[0] = self.parts.index("LongName")
        self.endless = False
        self.calls = []

    def __len__(self):
        return len(self.parts)

    def peak_memory(self):
        return 0

    def encode(self,s,add_special_tokens):
        return self.inputs[s] if s in self.inputs else [self.parts.index(ch) for ch in s]

    def decode(self,ids,**kwargs):
        if ids and ids[0]>=52001:
            return super().decode(ids,**kwargs)
        return "".join(self.parts[i] for i in ids)

    def __call__(self,*args,**kw):
        if args:
            return super().__call__(*args,**kw)
        assert kw["use_cache"] and kw["logits_to_keep"]==1
        tail = kw["input_ids"][0].tolist()
        step = kw["past_key_values"] or 0
        if not step:
            self.calls.append([])
        self.calls[-1].append(tail)
        choice = self.words[0] if self.endless else (self.parts.index('",') if step<27 else
                  self.parts.index('"')) if step%2 else self.words[step//2]
        logits = torch.full((1,1,len(self)),-1000.)
        logits[0,0,choice] = 1.
        return SimpleNamespace(logits=logits,past_key_values=step+1)


class Ablation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source,cls.history = d.history()
        cls.frozen = d.designs(cls.source)
        cls.data,cls.project,cls.files = d.bundle(cls.source)
        nb = json.loads(Path("notebooks/day5d_reward_candidates.ipynb").read_bytes())
        cls.cells = ["".join(x["source"]) for x in nb["cells"] if x["cell_type"]=="code"]

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.inputs = self.root/"input"/"nested"/"day"
        self.inputs.mkdir(parents=True)
        self.path = self.inputs/"day5d_project.zip"
        self.path.write_bytes(self.data)
        self.a,self.b = self.frozen.values()
        self.hf = Toy(self.source,self.history["C"])
        self.table = ds.codec(self.hf)
        self.decoder = ds.Decoder(self.hf,self.table)
        ds.session.configure(self.hf,self.b)
        self.slot = next(rc.slots(self.b))

    def test_history(self):
        stats = d.analyze(self.source,self.history)
        c = stats["conditions"]["C"]
        self.assertEqual(c["4"]["omissions"]["e"]["overall"],
                         dict(known=60,total=64,missing=43,unknown=4,rate=43/60))
        self.assertEqual(c["3"]["omissions"]["d"]["overall"]["missing"],0)
        self.assertEqual(c["5"]["omissions"]["e"]["present_True"]["missing"],1)
        self.assertEqual(c["all"]["only_e"],34)
        self.assertEqual(c["all"]["generated"]["total"],8515)
        self.assertEqual(c["all"]["policies"]["B"]["histogram"],[6,6,4,3,1])
        self.assertEqual(stats["relative_to_C"]["B"][d.c.PRIMARY]["paired_bootstrap95_pp"],[-31.25,-2.5])
        self.assertEqual(v.load()[1],self.history["B"])

    def test_frozen(self):
        self.assertEqual(len({rc.digest(m) for m in [self.source,self.a,self.b]}),3)
        for old,a,b in zip(rc.slots(self.source),rc.slots(self.a),rc.slots(self.b)):
            self.assertEqual(old,b)
            line, = [s for s in old["prompt"].splitlines(True) if s.startswith("Objects in this problem: ")]
            self.assertEqual(dict(old,prompt=old["prompt"].replace(line,"")),a)
            for key in ("prefix","suffix","date","stops","dtype","policy","feasibility"):
                self.assertEqual(self.a[key],self.source[key])
                self.assertEqual(self.b[key],self.source[key])

    def test_masks(self):
        m = ds.masks(self.table["pieces"])
        parts = self.hf.parts
        for s in (" abc","x,",'word"',"\ufffd","\u00e9","Special"):
            self.assertNotIn(parts.index(s),sum(m.values(),[]))
        for s in ("1A","_2",'"'):
            self.assertNotIn(parts.index(s),m["first"])
            self.assertIn(parts.index(s),m["more"])
        self.assertIn(parts.index("LongName"),m["first"])
        self.assertNotIn(parts.index('",'),m["last"])
        self.assertNotIn(parts.index('"}'),m["more"])
        with self.assertRaises(ValueError):
            ds.masks([])
        with self.assertRaises(ValueError):
            ds.distribution(torch.zeros(3),[])

    def test_distribution(self):
        lp = ds.distribution(torch.tensor([0.,.7,100.]),torch.tensor([0,1]))
        self.assertAlmostEqual(float(lp.exp().sum()),1.,places=6)
        self.assertAlmostEqual(float(lp[1]-lp[0]),1.,places=6)

    def test_cache_and_trace(self):
        r = self.decoder.draw(self.slot)
        self.assertEqual(list(json.loads(r["raw"])),ds.KEYS)
        self.assertEqual(len(r["actions"]),28)
        self.assertEqual(self.hf.decode(r["generated_ids"]),r["raw"])
        self.assertTrue(all(s["termination"]==s["end"] for s in r["identifiers"]))
        self.assertEqual(sum(self.hf.calls[0],[]),r["input_ids"]+r["generated_ids"][:r["actions"][-1][0]])
        self.assertEqual(sorted(r["forced"]+[a[0] for a in r["actions"]]),list(range(len(r["generated_ids"]))))
        ds.checker(self.table)(r)
        r["actions"][1][1]="first"
        with self.assertRaises(ValueError):
            ds.checker(self.table)(r)

    def test_no_repairs(self):
        self.hf.words = [self.hf.parts.index("a")]*14
        row = self.decoder.draw(self.slot)
        reasons = rc.parse(row["raw"])["reasons"]
        self.assertIn("unchanged a",reasons)
        self.assertIn("duplicate value 'a'",reasons)
        self.assertEqual(len(self.hf.seeds),1)

    def test_cap(self):
        self.hf.endless = True
        row = self.decoder.draw(self.slot)
        self.assertTrue(row["truncated"])
        self.assertEqual(len(row["generated_ids"]),250)
        self.assertLess(row["passes"],250)
        ds.checker(self.table)(row)

    def test_scaffold_cap(self):
        with patch.object(ds,"CAP",2):
            row = self.decoder.draw(self.slot)
            self.assertEqual(row["passes"],0)
            self.assertTrue(row["truncated"])
            self.assertEqual(row["forced"],[0,1])

    def test_resume(self):
        with contextlib.redirect_stdout(io.StringIO()):
            for n in (1,3,3):
                rows = ds.generate(self.root,self.b,self.project,self.hf,self.decoder,n)
        self.assertEqual(len(self.hf.seeds),3)
        with self.assertRaises(ValueError):
            ds.verify(rows,self.a,self.project)
        journal = self.root/"D-B/hf.jsonl"
        journal.write_bytes(journal.read_bytes()[:-5])
        with self.assertRaises(ValueError):
            ds.resume(self.root,self.b,self.project)

    def test_interruption(self):
        with patch.object(self.decoder,"draw",side_effect=RuntimeError("bad decoder")):
            with self.assertRaises(RuntimeError):
                ds.generate(self.root,self.b,self.project,self.hf,self.decoder)
        self.assertTrue((self.root/"D-B/failure.json").exists())
        with self.assertRaises(ValueError):
            ds.resume(self.root,self.b,self.project)

    @contextlib.contextmanager
    def kernel(self):
        ns = {}
        with patch.dict(sys.modules),patch.object(sys,"path",sys.path[:]),contextlib.redirect_stdout(io.StringIO()):
            for key in self.files:
                if key.endswith(".py"):
                    sys.modules.pop(key[:-3],None)
            with patch("importlib.metadata.version",return_value="simulated"):
                exec(self.cells[0],ns)
            ns.update(INPUTS=self.root/"input",WORK=self.root,OUTPUT=self.root/"out")
            yield ns

    def test_preview(self):
        self.assertEqual(len(self.cells),13)
        with self.kernel() as ns:
            for _ in range(2):
                for cell in self.cells[1:]:
                    exec(cell,ns)
            self.assertEqual(ns["FILES"],self.files)
            self.assertEqual(ns["PROJECT"],self.project)
            self.assertEqual(ns["frozen"],self.frozen)
            self.assertFalse(ns["RUN_A"] or ns["RUN_B"])
            with ZipFile(self.path) as z:
                z.extractall(self.inputs)
            with self.assertRaises(ValueError):
                exec(self.cells[1],ns)
            self.path.unlink()
            (self.inputs/"day5d_session.py").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                exec(self.cells[1],ns)

    def test_mock(self):
        with ZipFile(self.path) as z:
            z.extractall(self.inputs)
        self.path.unlink()
        with self.kernel() as ns:
            for cell in self.cells[1:5]:
                exec(cell,ns)
            ns.update(RUN_A=True,day5d_model=self.hf)
            for cell in self.cells[5:]:
                exec(cell,ns)
            self.assertEqual(len(self.hf.seeds),80)
            recovered = ds.recover(ns["OUTPUT"]/"D-A.zip",self.root/"backup",self.a,self.project,v.extract)
            self.assertEqual(len(recovered),80)
            ns.update(RUN_A=False,RUN_B=True)
            for _ in range(2):
                for cell in self.cells[5:]:
                    exec(cell,ns)
            self.assertEqual(self.hf.seeds,list(range(52001,52081))*2)
            rows = ds.load(ns["archive"],self.frozen,self.project,v.extract)
            with ZipFile(ns["OUTPUT"]/"D-B.zip") as z:
                z.extractall(self.root/"expanded")
            restored = ds.recover(self.root/"expanded",self.root/"backup",self.b,self.project,v.extract)
            self.assertEqual(restored,rows["D-B"])
            combined = d.analyze(self.source,dict(self.history,**rows))
            self.assertEqual(combined["conditions"]["D-A"]["all"]["policies"]["A"]["valid"],60)
            for name in self.frozen:
                p = combined["conditions"][name]["all"]["policies"]["B"]
                self.assertEqual((p["valid"],p["complete"],p["unique"]),(80,20,1))
                self.assertTrue(all(combined["targets"][name].values()))
                self.assertEqual(combined["relative_to_C"][name][d.c.PRIMARY]["transitions"]["invalid_to_valid"],53)
            self.assertIn("Prefer D-A",combined["review"])

    @historical_ledger()
    def test_costs(self):
        costs = d.projections(self.frozen)
        self.assertEqual(len(costs),36)
        for x in costs:
            self.assertFalse(x["live_ready"])
            self.assertEqual(x["maximum"],32768*x["requests"])
            self.assertEqual(x["requests"],5*x["complete"] if x["scope"]=="complete"
                             else {0:60,8:84,20:100}[x["complete"]])
