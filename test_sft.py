"""Day 4A offline invariants. No model, credential or network access."""
import ast
from collections import Counter
import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import attacker
from base_swapper import digest
import difficulty
import pilot
from prompts import inverse, SYNTHETIC
import sft
import sft_candidates as gen


class Qualification(unittest.TestCase):
    def score(self, letters):
        labels = dict(V="valid", I="illegal_action", U="unsatisfied_goal", T="truncated",
                      X="unparseable_output", A="api_error", M="invalid_mapping", E="empty_answer",
                      R="refused", F="malformed_response", B="internal_error")
        return sft.score([labels[x] for x in letters])

    def test_exact_threshold(self):
        self.assertEqual(self.score("IIUVV")["decision"], "qualified")
        self.assertEqual(self.score("IUVVV")["decision"], "definitely_below")
        self.assertEqual(self.score("IIUTX")["decision"], "qualified")

    def test_no_evaluable_plans(self):
        for pattern in ("TTTTT","XXXXX","TTXER"):
            x = self.score(pattern)
            self.assertEqual((x["decision"],x["lower"],x["upper"]), ("unresolved",0,1))
            self.assertIsNone(x["conditional"])
            self.assertEqual((x["evaluable"], x["non_success"]), (0,1))

    def test_different_denominators(self):
        x = self.score("IUVTX")
        self.assertEqual((x["decision"], x["confirmed"], x["counts"]["truncated"]), ("unresolved",2,1))
        self.assertEqual((x["lower"],x["upper"],x["conditional"],x["non_success"]), (.4,.8,2/3,.8))

    def test_incomplete(self):
        for pattern in ("IIU", "IIUVA","IIUVM","IIUVF","IIUVB",""):
            self.assertEqual(self.score(pattern)["decision"], "incomplete")
        self.assertEqual(self.score("IIUVA")["observed"], 4)
        self.assertIsNone(self.score("AAAAA")["non_success"])
        self.assertEqual(self.score("VVT")["missing"], 2)
        with self.assertRaises(ValueError):
            self.score("VVVVVV")
        with self.assertRaises(ValueError):
            sft.score(["unknown"])


class Pilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = difficulty.audit()
        cls.rows = sft.split(cls.data)
        cls.excluded = {digest(r["mapping"]) for r in sft.r1.cohort().values()} | {digest(SYNTHETIC)}
        cls.randoms, _ = gen.random_candidates(cls.excluded)

    def test_partition(self):
        self.assertEqual(self.rows, sft.split(self.data))
        self.assertNotEqual(self.rows, sft.split(self.data, 43))
        self.assertEqual(len(self.rows),600)
        dev = {r["structural"] for r in self.rows if r["development"]}
        pools = {k:{r["structural"] for r in self.rows if r["pool"]==k} for k in ["excluded","screen","held"]}
        self.assertEqual(pools["excluded"],dev)
        self.assertEqual([len(x) for x in pools.values()], [20,194,48])
        self.assertEqual(len(set.union(*pools.values())),262)
        self.assertEqual({r["problem"] for r in self.rows if r["development"]}, {p.id for p in pilot.problems()})

    def test_assignments(self):
        slots = sft.assignments(self.rows,50)
        self.assertEqual(slots,sft.assignments(self.rows,50))
        for group in slots:
            self.assertEqual({r["pool"] for r in group},{"screen"})
            for k in ("structural","problem"):
                self.assertEqual(len({r[k] for r in group}),5)

    def test_random_and_exclusions(self):
        self.assertEqual(self.randoms,gen.random_candidates(self.excluded)[0])
        hashes = {r["fingerprint"] for r in self.randoms}
        self.assertEqual(len(hashes),50)
        self.assertFalse(hashes & self.excluded)
        for c in self.randoms:
            reverse = inverse(c["mapping"])
            self.assertTrue(all(reverse[v]==k for k,v in c["mapping"].items()))
        accepted, rejects = gen.random_candidates(self.excluded | hashes, 1)
        self.assertEqual(len(rejects),50)
        self.assertNotIn(accepted[0]["fingerprint"], hashes)

    def test_serialization(self):
        for r in self.randoms:
            text = sft.serialize(r["mapping"])
            self.assertEqual(set(text), {"prompt","completion"})
            self.assertEqual(text["prompt"], sft.PROMPT)
            self.assertIn(sft.render_domain(),text["prompt"])
            self.assertEqual(list(json.loads(text["completion"]).items()),list(r["mapping"].items()))
            for word in ("candidate_id","reward","failure rate","planner","truncated","instance-"):
                self.assertNotIn(word,text["prompt"])
        with self.assertRaises(ValueError):
            sft.serialize({})

    def test_notebook_and_bundle(self):
        path = Path(__file__).parent/"notebooks/day4_sft_candidates.ipynb"
        data = json.loads(path.read_text(encoding="utf-8"))
        for cell in data["cells"]:
            if cell["cell_type"]=="code":
                code = "".join(cell["source"])
                ast.parse(code,feature_version=(3,10))
                compile(code,cell["id"],"exec")
                self.assertEqual(cell["outputs"],[])
                self.assertIsNone(cell["execution_count"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            revision = gen.bundle(root/"input.zip",self.excluded)
            with ZipFile(root/"input.zip") as z:
                self.assertEqual(set(z.namelist()),set(gen.FILES)|{"excluded.json"})
                z.extractall(root)
            self.assertEqual(revision,gen.project_hash(root,self.excluded))

    def test_base_attempt_limit_and_resume(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args = (attacker.MockGenerator(),Path(tmp),"test",self.excluded)
            first, bad = gen.generate_base(*args,target=4,limit=3)
            self.assertEqual((len(first),len(bad)),(2,1))
            full, bad = gen.generate_base(*args,target=4,limit=6)
            self.assertEqual(full[:2],first)
            self.assertEqual((len(full),len(bad)),(4,1))
            with self.assertRaises(FileNotFoundError):
                gen.import_base(Path(tmp),"test",self.excluded)

    def test_kaggle_import_with_temporary_synthetic_history(self):
        class Stub(attacker.MockGenerator):
            info = dict(mode="hf", model=attacker.MODEL, tokenizer=attacker.MODEL,
                        model_revision="a"*40, tokenizer_revision="a"*40, dtype="torch.float16")

            def generate(self, text, config):
                return super().generate(text,config) | dict(limit_reached=False,generated_tokens=1,latency_s=0)

        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            expected = gen.generate_base(Stub(),root,"fixture",self.excluded,target=3,limit=4)
            self.assertEqual(gen.import_base(root,"fixture",self.excluded,3), expected)
            with self.assertRaises(ValueError):
                gen.import_base(root,"different",self.excluded,3)
            rows = pilot.read_rows(root/"hf.jsonl")
            rows[0]["mapping"]["stack"] = "tampered"
            sft.write_lines(root/"hf.jsonl",rows)
            with self.assertRaises(ValueError):
                gen.import_base(root,"fixture",self.excluded,3)

    def test_end_to_end_isolation(self):
        def history():
            return {p:sha256(p.read_bytes()).digest() for p in pilot.RESULTS.glob("live*") if p.is_file()}
        before = history()
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch("socket.socket",side_effect=AssertionError), \
                patch("openrouter_r1.live_transport",side_effect=AssertionError), \
                patch("attacker.load_hf",side_effect=AssertionError), \
                patch("difficulty.audit",return_value=self.data):
            root = Path(tmp)
            real = sft.run(root=root)
            self.assertEqual((real["missing_base"],real["examples"]),(50,0))
            self.assertEqual((root/"real/sft.jsonl").read_bytes(),b"")
            mock = sft.run(mock=True,root=root)
            self.assertEqual((mock["examples"],mock["real_eligible"]),(20,0))
            self.assertFalse((root/"mock/sft.jsonl").exists())
            self.assertEqual((root/"real/sft.jsonl").read_bytes(),b"")
            rows = pilot.read_rows(root/"mock/manifest.jsonl")
            self.assertEqual(len({r["job_id"] for r in rows}),500)
            self.assertEqual(Counter(r["candidate_id"] for r in rows).most_common(),[(r["candidate_id"],5) for r in rows[::5]])
            self.assertEqual([r["problem"] for r in rows[:250]],[r["problem"] for r in rows[250:]])
            self.assertEqual(len({r["fingerprint"] for r in rows}),100)
            examples = pilot.read_rows(root/"mock/mock-only.jsonl")
            self.assertEqual(len({r["completion"] for r in examples}),20)
            self.assertTrue(all(r["prompt"]==sft.PROMPT for r in examples))
            candidates = pilot.read_rows(root/"mock/candidates.jsonl")
            row = pilot.read_rows(root/"mock/mock-responses.jsonl")[0]
            for mode, responses in [("live",[row]), ("mock",[row,row]), ("mock",[row|{"request":{}}])]:
                with self.assertRaises(ValueError):
                    sft.evaluate_rows(rows,candidates,responses,mode)
        self.assertEqual(before,history())
