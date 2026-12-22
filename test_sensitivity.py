"""Offline sensitivity checks. All generated journals use temporary directories."""
from contextlib import redirect_stdout
from decimal import Decimal as D
import io
import json
from pathlib import Path
import tempfile
import unittest

import analyze
from deepseek import FLASH, PRO
import pilot


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def simulate(self, model, name, count=2, limit=8192):
        return pilot.run("mock", count, limit, D("1"), self.root, model=model, experiment=name)

    def test_models_and_costs(self):
        for model, expected in [(FLASH, "0.410381700"), (PRO, "1.373141880")]:
            jobs = list(pilot.jobs(8192, model))
            self.assertEqual(len(jobs), 40)
            self.assertEqual(sum(pilot.maximum(b) for _, _, b in jobs), D(expected))
            result = self.simulate(model, model)
            self.assertEqual(result["attempts"], 4)
            self.assertEqual(list(result["models"]), [model])
            self.assertEqual(result["models"][model]["submitted"], 4)
            rows = pilot.read_rows(self.root / f"mock.{model}.jsonl")
            self.assertTrue(all(r["request"]["model"] == model for r in rows))
            self.assertEqual([r["blocks"] for r in rows], [4, 4, 3, 3])

    def test_default_legacy_identity(self):
        self.assertEqual(list(pilot.jobs()), list(pilot.jobs(3072, "all")))
        self.assertEqual(pilot.identity("live", list(pilot.jobs()), None), "live-0f624ccbc25bbd41")
        self.assertEqual(self.simulate("all", None, 1, 3072)["run_id"], "mock-1715bec8bcb799b7")

    def test_isolated_extension(self):
        self.simulate("all", None, 1, 3072)
        original = (self.root / "mock.jsonl").read_bytes()
        first = self.simulate(FLASH, "flash-8192", 1)
        second = self.simulate(FLASH, "flash-8192")
        self.assertEqual(first["run_id"], second["run_id"])
        self.assertEqual(second["attempts"], 4)
        self.assertEqual(self.simulate(FLASH, "flash-8192")["ledger_usd"], second["ledger_usd"])
        self.assertNotEqual(self.simulate(FLASH, "other")["run_id"], first["run_id"])
        self.assertEqual((self.root / "mock.jsonl").read_bytes(), original)
        for model, limit in [(PRO, 8192), (FLASH, 3072), ("all", 8192)]:
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                self.simulate(model, "flash-8192", limit=limit)

    def test_unsafe_name(self):
        for name in ("", ".", "../file", "a/b", "x\\y", "x:y", "A", "a"*49):
            with self.assertRaises(ValueError):
                pilot.stem_for("live", name)

    def test_shared_ledger_without_summary_double_count(self):
        # Synthetic journal data only. Do not dispatch or read a key.
        for name, cost in [(None, "0.31"), ("other", "0.15"), ("current", "0.11")]:
            stem = pilot.stem_for("live", name)
            row = dict(attempt=1, run_id=stem, mode="live", ledger_usd=cost, review=False)
            if name:
                row["experiment"] = name
            (self.root / f"{stem}.jsonl").write_text(json.dumps(row)+"\n")
            (self.root / f"{stem}-summary.json").write_text(json.dumps(dict(attempts=1, ledger_usd=cost)))
        self.simulate(FLASH, "other")
        rows, total, review = pilot.ledger(self.root, "live", "live.current")
        self.assertEqual((len(rows), total, review), (1, D("0.57"), False))
        with redirect_stdout(io.StringIO()) as output:
            pilot.run("dry-run", 20, 8192, D("0.9"), self.root, model=FLASH, experiment="new")
        self.assertIn("Budget insufficient", output.getvalue())
        self.assertIn("Previous live peak ledger USD 0.57", output.getvalue())
        self.assertFalse((self.root / "live.new.jsonl").exists())

    def test_missing_metadata_and_censoring(self):
        self.simulate(FLASH, "pairs")
        rows = [analyze.measurement(r) for r in pilot.read_rows(self.root / "mock.pairs.jsonl")]
        for r, n in zip(rows, [50, 100, None, 33]):
            r["reasoning_tokens"] = n
        rows[1].update(status="truncated", truncated=True)
        matched = analyze.pairs(rows, FLASH)
        self.assertEqual(matched[0]["pct"], 100)
        self.assertFalse(matched[0]["valid"])
        self.assertTrue(matched[0]["truncated"])
        self.assertEqual(analyze.paired_stats(matched), [2, 1, 1, 0, 0, 50, 50])
        self.assertIsNone(matched[1]["pct"])
        self.assertEqual(len(analyze.pairs(rows[:-1], FLASH)), 1)
        self.assertIsNone(analyze.stats([rows[2]])[6])
        with self.assertRaises(ValueError):
            analyze.pairs(rows + rows[:1], FLASH)

    def test_budget_transitions(self):
        self.simulate(FLASH, "future")
        future = [analyze.measurement(r) for r in pilot.read_rows(self.root / "mock.future.jsonl")]
        base = [dict(r, max_tokens=3072, status="truncated", truncated=True) for r in future]
        base[-1].update(status="valid", truncated=False)
        for r, status in zip(future, ["valid", "truncated", "illegal_action", "unsatisfied_goal"]):
            r["status"] = status
        future[0]["reasoning_tokens"] += 10
        self.assertEqual(analyze.compare(base, []), [])
        changes = analyze.compare(base, list(reversed(future)))
        self.assertEqual([r[4] for r in changes], ["recovered", "still truncated", "incorrect", "lost valid"])
        self.assertEqual(changes[0][5:], [10, 0, D(0), D(0)])

