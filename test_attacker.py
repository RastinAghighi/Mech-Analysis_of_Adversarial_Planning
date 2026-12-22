import ast
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

import attacker
from attacker import HFGenerator, MockGenerator, ORDER, check, prompt, settings, validated
from blocksworld import DATA, load_problem
from evaluate import PLAN, evaluate
from generate_mappings import read_records, run
from prompts import inverse, render_plan, render_prompt


class BaseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_context_order_settings(self):
        self.assertEqual(ORDER, tuple("pick-up put-down stack unstack on ontable clear holding handempty a b c d e".split()))
        gen = MockGenerator()
        gen.begin = Mock(wraps=gen.begin)
        gen.generate = Mock(wraps=gen.generate)
        rows, _ = run(gen, self.root, count=1)
        gen.begin.assert_called_once_with(42, 0)
        calls = gen.generate.call_args_list
        self.assertEqual(list(rows[0]["history"]), list(ORDER))
        self.assertEqual(len(calls), 16)
        self.assertIn("Previously accepted replacements: (none)", calls[0].args[0])
        self.assertIn("pick-up -> fall", calls[1].args[0])
        self.assertEqual(calls[1].args, calls[2].args)
        self.assertNotIn("put-down -> fall", calls[3].args[0])
        self.assertIn("Rename this symbol: e", calls[-1].args[0])
        self.assertNotIn("Initial conditions", calls[-1].args[0])
        self.assertNotIn(render_plan(PLAN), calls[-1].args[0])
        self.assertEqual(calls[0].args[1], dict(do_sample=True, temperature=0.7, top_p=1.0,
                                              top_k=0, max_new_tokens=32))

    def test_rejections(self):
        for raw in (None, 5, [], "", "  ", "two words", "99ok", "yes.", "x\ny", "Here is my answer: y", "é", "a/b"):
            self.assertIsNotNone(check(raw, "a", {})[1])
        self.assertEqual(check(" sun\n", "a", {}), ("sun", None))
        self.assertEqual(check("a", "a", {})[1], "unchanged")
        self.assertEqual(check("sun", "a", {"b": "sun"})[1], "duplicate")
        self.assertEqual(check("Sun_2-3", "a", {})[1], None)

    def test_history_and_failure(self):
        rows, _ = run(MockGenerator(), self.root, count=3)
        self.assertEqual(rows, read_records(self.root / "mock.jsonl"))
        self.assertEqual(rows[0]["first_outputs"]["pick-up"], " fall\n")
        self.assertEqual(rows[0]["history"]["pick-up"][0]["normalization"], "strip")
        self.assertEqual(rows[0]["history"]["put-down"][0]["reason"], "duplicate")
        self.assertEqual(rows[0]["mapping"]["put-down"], "orbit")
        self.assertEqual(rows[2]["missing"], ["holding"])
        self.assertEqual(rows[2]["status"], "failed")
        self.assertEqual(len(rows[2]["history"]["holding"]), 3)
        self.assertIn("e", rows[2]["mapping"])
        for bad in [rows[2], None, {}, dict(status="valid", mapping=rows[2]["mapping"]),
                    dict(status="valid", mapping=rows[0]["mapping"] | {"a": "a"})]:
            with self.assertRaises(ValueError):
                validated(bad)

    def test_limit(self):
        rows, summary = run(MockGenerator(), self.root, count=1, attempts=1)
        self.assertEqual(summary["calls"], 14)
        self.assertEqual(rows[0]["missing"], ["put-down", "clear"])
        with self.assertRaises(ValueError):
            run(MockGenerator(), self.root, attempts=0)

    def test_resume(self):
        run(MockGenerator(), self.root, count=3)
        gen = MockGenerator()
        gen.begin = Mock(wraps=gen.begin)
        rows, _ = run(gen, self.root, count=5)
        self.assertEqual([c.args for c in gen.begin.call_args_list], [(45, 3), (46, 4)])
        self.assertEqual(rows, run(MockGenerator(), self.root / "fresh")[0])
        self.assertEqual(rows, run(MockGenerator(), self.root, count=1)[0])
        for kwargs in ({"seed": 43}, {"max_new_tokens": 16}, {"attempts": 4}):
            with self.assertRaises(ValueError):
                run(MockGenerator(), self.root, **kwargs)
        other = run(MockGenerator(), self.root / "other", seed=43)[0]
        self.assertNotEqual(rows[0]["mapping"], other[0]["mapping"])

    def test_roundtrip(self):
        rows, _ = run(MockGenerator(), self.root, count=1)
        mapping = validated(rows[0])
        reverse = inverse(mapping)
        self.assertEqual([reverse[mapping[s]] for s in ORDER], list(ORDER))
        problem = load_problem(DATA / "generated_basic/instance-1.pddl")
        self.assertIn("Goal conditions: peak lift low", render_prompt(problem, mapping))
        result = evaluate(problem, render_plan(PLAN, mapping), mapping)
        self.assertEqual(result.status, "valid")
        self.assertEqual(result, evaluate(problem, render_plan(PLAN)))

    def test_metrics(self):
        _, m = run(MockGenerator(), self.root)
        self.assertEqual((m["valid"], m["failed"], m["calls"]), (4, 1, 76))
        self.assertEqual(m["first_acceptance"], 65/70)
        self.assertEqual(m["final_acceptance"], 69/70)
        self.assertEqual(m["duplicate_rate"], 2/76)
        self.assertEqual(m["invalid_format_rate"], 4/76)
        self.assertEqual(m["unchanged_rate"], 1/76)
        self.assertEqual(m["attempts_per_symbol"], 76/70)
        self.assertEqual(m["diversity_pairs"], 6)
        self.assertAlmostEqual(m["mean_jaccard_distance"], 0.5483430799220274)
        self.assertEqual(m["unique_replacements"], 24)
        self.assertIsNone(m["generated_tokens"])
        self.assertIsNone(m["peak_allocated_bytes"])

    def test_mock_isolation(self):
        with patch.dict(sys.modules, {"torch": None, "transformers": None}), \
             patch("socket.socket", side_effect=AssertionError), patch("generate_mappings.os.environ", {}):
            run(MockGenerator(), self.root, count=1)
        self.assertFalse((self.root / "hf.jsonl").exists())
        fake = MockGenerator()
        fake.info = dict(fake.info, mode="hf")
        rows, _ = run(fake, self.root, count=1)
        self.assertNotEqual(rows[0]["run_id"], read_records(self.root / "mock.jsonl")[0]["run_id"])
        self.assertTrue((self.root / "hf.jsonl").is_file())

    def test_fake_transformers(self):
        torch, model, tok = MagicMock(), MagicMock(), MagicMock()
        tok.eos_token_id, tok.unk_token_id = 2, None
        tok.convert_tokens_to_ids.side_effect = [3, 2]
        tok.apply_chat_template.return_value = "chat"
        tok.return_value.to.return_value = {"input_ids": Mock(shape=(1, 4))}
        output = MagicMock()
        output.__getitem__.return_value.tolist.return_value = [101, 3]
        model.generate.return_value = [output]
        tok.decode.return_value = "lift"
        backend = HFGenerator(torch, model, tok, {})
        backend.begin(10, 0)
        trial = attacker.sample(backend, "a", {}, settings())
        self.assertTrue(trial["accepted"])
        self.assertEqual(trial["generated_tokens"], 2)
        model.eval.assert_called_once()
        torch.inference_mode.assert_called_once()
        torch.manual_seed.assert_called_once_with(10)
        tok.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": prompt("a", {})}], tokenize=False, add_generation_prompt=True)
        output.__getitem__.assert_called_once_with(slice(4, None))
        self.assertEqual(tok.decode.call_args.args[0], [101])
        self.assertEqual(model.generate.call_args.kwargs["eos_token_id"], [2, 3])
        output.__getitem__.return_value.tolist.return_value = [101]
        self.assertEqual(attacker.sample(backend, "a", {}, settings(1))["reason"], "token_limit")

    def test_notebook(self):
        root = Path(__file__).parent.resolve()
        path = root / "notebooks/day3_base_swapper.ipynb"
        nb = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((nb["nbformat"], nb["nbformat_minor"]), (4, 5))
        cells = nb["cells"]
        self.assertEqual(len({c["id"] for c in cells}), len(cells))
        code = {}
        for cell in cells:
            self.assertIn(cell["cell_type"], ("markdown", "code"))
            self.assertIsInstance(cell["metadata"], dict)
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                source = "".join(cell["source"])
                ast.parse(source, feature_version=(3, 10))
                compile(source, cell["id"], "exec")
                code[cell["id"]] = source
        self.assertEqual(len(code), 9)
        self.assertIn("RUN_FIVE = False", code["extend"])
        self.assertIn('get_secret("HF_TOKEN")', code["secret"])
        self.assertNotIn("DEEPSEEK_API_KEY", path.read_text(encoding="utf-8"))
        # Exercise the local upload path and mapping cells without GPU, git or authentication.
        scope = dict(sys=sys, Path=Path)
        with patch.object(sys, "path", sys.path[:]), contextlib.redirect_stdout(io.StringIO()):
            exec(code["load-project"].replace('UPLOAD = ""', f'UPLOAD = {str(root)!r}'), scope)
            scope["load_attacker"] = lambda revision: MockGenerator()
            exec(code["load-model"], scope)
            scope["OUT"] = scope["options"]["output"] = self.root
            exec(code["first-mapping"], scope)
            exec(code["extend"], scope)
            self.assertEqual(len(scope["rows"]), 1)
            exec(code["extend"].replace("RUN_FIVE = False", "RUN_FIVE = True"), scope)
            self.assertEqual(len(scope["rows"]), 5)
            exec(code["report"].replace("hf.", "mock.").replace("hf-", "mock-"), scope)
