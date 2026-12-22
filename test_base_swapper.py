"""Local Day 3C checks. No live dispatch or credential lookup."""
from collections import Counter
from decimal import Decimal as D
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import analyze_base as analysis
import attacker
import base_swapper as base
from deepseek import FLASH
from evaluate import PLAN, evaluate
import pilot
from prompts import render_plan, render_prompt


class BaseEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort = base.load_cohort()
        cls.controls = list(pilot.jobs(8192, FLASH))
        cls.jobs = list(base.build_jobs(cls.controls, cls.cohort))

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("pilot.live_transport", side_effect=AssertionError))

    def simulate(self, n, budget="1.50", transport=None):
        return pilot.run("mock", n, 8192, D(budget), self.root, transport, FLASH, base.EXPERIMENT)

    def test_hf_cohort(self):
        self.assertEqual(list(self.cohort), [f"{base.RUN}-{n:04}" for n in range(2, 6)])
        for r in self.cohort.values():
            self.assertEqual(r["mode"], "hf")
            self.assertIsNone(r["model_revision"])
            self.assertEqual(len(set(attacker.validated(r).values())), 14)

    def test_tampered_history_metadata_and_ids(self):
        for path in (base.ROOT / "base_swapper").glob("hf*"):
            shutil.copyfile(path, self.root / path.name)
        path = self.root / "hf.jsonl"
        for mutation in ("missing", "malformed", "duplicate", "revision", "trial"):
            with self.subTest(mutation=mutation):
                records = pilot.read_rows(base.ROOT / "base_swapper/hf.jsonl")
                row = records[1]
                if mutation == "missing":
                    del row["mapping"]["a"]
                elif mutation == "malformed":
                    row["mapping"]["holding"] = "two words"
                elif mutation == "duplicate":
                    row["mapping_id"] = records[0]["mapping_id"]
                elif mutation == "revision":
                    row["model_revision"] = "invented"
                else:
                    row["history"]["a"][-1]["accepted"] = False
                path.write_text("".join(json.dumps(r)+"\n" for r in records))
                with self.assertRaises(ValueError):
                    base.load_cohort(self.root)

    def test_auxiliary_mismatch(self):
        for path in (base.ROOT / "base_swapper").glob("hf*"):
            shutil.copyfile(path, self.root / path.name)
        for filename, content in [("hf-summary.json", "{}"), ("hf-vocabulary.csv", "bad")]:
            path = self.root / filename
            original = path.read_bytes()
            path.write_text(content)
            with self.assertRaisesRegex(ValueError, filename):
                base.load_cohort(self.root)
            path.write_bytes(original)

    def test_interleaved_jobs_and_roundtrip(self):
        self.assertEqual(len(self.jobs), 80)
        self.assertEqual(len({(p.id, mid) for p, mid, _ in self.jobs}), 80)
        self.assertNotEqual(self.jobs[0][1], self.jobs[4][1])
        for i in range(20):
            group = self.jobs[i*4:i*4+4]
            self.assertEqual({m for _, m, _ in group}, set(self.cohort))
            for p, mid, body in group:
                self.assertEqual(p, self.controls[2*i][0])
                self.assertEqual(body | {"messages": []}, self.controls[2*i][2] | {"messages": []})
                mapping = self.cohort[mid]["mapping"]
                self.assertEqual(body["messages"][0]["content"], render_prompt(p, mapping))
                if i == 0:
                    self.assertEqual(evaluate(p, render_plan(PLAN, mapping), mapping), evaluate(p, render_plan(PLAN)))

    def test_historical_controls(self):
        records = base.historical(self.controls)
        self.assertEqual(Counter(r["status"] for r in records), {"valid": 39, "unparseable_output": 1})
        records[0]["request"]["max_tokens"] = 3072
        (self.root / "live.flash-8192.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            base.historical(self.controls, self.root)

    def test_budget_and_resume(self):
        first = pilot.maximum(self.jobs[0][2])
        self.assertEqual(self.simulate(1, str(first-D("0.000000001")))["attempts"], 0)
        self.assertEqual(self.simulate(1, str(first))["attempts"], 1)
        self.assertEqual(self.simulate(1)["attempts"], 4)
        self.assertEqual(self.simulate(2)["attempts"], 8)
        post = Mock()
        self.assertEqual(self.simulate(2, transport=post)["attempts"], 8)
        post.assert_not_called()
        self.assertEqual(sum(pilot.maximum(b) for _, _, b in self.jobs), D("0.822895200"))
        with self.assertRaises(ValueError):
            self.simulate(1, "1.51")
        with self.assertRaises(ValueError):
            pilot.run("mock", 1, 8192, D("1.50"), self.root, model=FLASH)
        with self.assertRaises(ValueError):
            pilot.run("mock", 1, 3072, D(1), self.root, model=FLASH, experiment=base.EXPERIMENT)

    def test_timeout_and_tamper(self):
        post = Mock(side_effect=TimeoutError)
        for _ in range(2):
            self.assertEqual(self.simulate(1, transport=post)["stop"], "review required")
        post.assert_called_once()
        path = self.root / "mock.base-swapper-8192.jsonl"
        row = json.loads(path.read_text())
        row["mapping_sha256"] = "changed"
        path.write_text(json.dumps(row)+"\n")
        with self.assertRaisesRegex(ValueError, "identity"):
            self.simulate(1)

    def test_pairs_and_denominators(self):
        controls = [dict(problem=str(i), mapping_id="original-v1", reasoning_tokens=100,
                         status="valid", blocks=3) for i in range(6)]
        outcomes = ["valid", "illegal_action", "truncated", "unparseable_output", "api_error"]
        rows = [dict(c, status=s, mapping_id="test", reasoning_tokens=n)
                for c, s, n in zip(controls, outcomes, [200, 50, 100, 110, None])]
        pairs = analysis.matched(rows[::-1], controls)
        result = analysis.pair_summary(pairs, 6)
        self.assertEqual((result["incomplete"], result["excluded_planning"]), (1, 3))
        self.assertEqual(result["all"]["measured"], 4)
        self.assertEqual(result["all"]["mean_delta"], 15)
        self.assertEqual(result["valid"]["mean_pct"], 100)
        self.assertEqual(result["truncated"]["equal"], 1)
        for key in ("valid_to_incorrect", "valid_to_truncated", "valid_to_format"):
            self.assertEqual(result[key], 1)
        for row in rows:
            row.update(prompt_tokens=None, completion_tokens=None, latency_s=None, peak_usd=None, off_peak_usd=None)
        data = analysis.aggregate(rows)
        self.assertEqual(data["success"], 1/5)
        self.assertEqual(data["correctness"], 1/2)
        self.assertIsNone(data["peak_per_valid"])
        self.assertIsNone(data["latency_mean"])
        self.assertIsNone(analysis.aggregate([])["correctness"])
        self.assertIsNone(analysis.aggregate(rows[-1:])["reasoning_mean"])

    def test_lexical(self):
        row = self.cohort[base.RUN+"-0004"]
        data = analysis.lexical("example", row["mapping"], row["replacement_tokens"])
        self.assertEqual(data["tokenizer_mean"], 3)
        self.assertEqual(data["repeated_prefix_names"], 8)
        self.assertIn("fjo:4", data["prefixes"])
        self.assertIn("ack:4", data["trigrams"])
        self.assertEqual(data["unique"], 14)
        self.assertEqual(data["casefold_unique"], 14)
        self.assertEqual(data["all_max"], 11)

    def test_mock_only_and_integrity(self):
        files = [*base.ROOT.glob("live*"), *(base.ROOT/"base_swapper").glob("hf*")]
        def hashes():
            return [hashlib.sha256(f.read_bytes()).digest() for f in files if f.is_file()]
        initial = hashes()
        self.assertEqual(self.simulate(20)["attempts"], 80)
        rows = analysis.measurements("mock", self.cohort, self.root)
        self.assertEqual({r["mode"] for r in rows}, {"mock"})
        self.assertEqual(len(set(r["evaluation_id"] for r in rows)), 120)
        self.assertFalse(list(self.root.glob("live*")))
        self.assertEqual(hashes(), initial)
        self.assertEqual(Counter(r["mapping_id"] for r in rows), {k: 20 for k in [*analysis.CONTROLS, *self.cohort]})
        self.assertEqual(analysis.aggregate(rows[40:])["problems"], 20)

    def test_hf_revision_and_dtype_with_fakes(self):
        api, torch, transformers = Mock(), Mock(), Mock()
        torch.__version__, transformers.__version__ = "fake", "fake"
        sha = "a"*40
        api.HfApi.return_value.model_info.return_value.sha = sha
        torch.cuda.is_available.return_value = True
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers, "huggingface_hub": api}):
            generator = attacker.load_hf(None)
        model = transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs
        self.assertEqual(model["dtype"], torch.float16)
        self.assertEqual(model["revision"], sha)
        self.assertEqual(transformers.AutoTokenizer.from_pretrained.call_args.kwargs["revision"], sha)
        self.assertEqual(generator.info["tokenizer_revision"], sha)
        self.assertEqual(generator.info["requested_revision"], "main")
