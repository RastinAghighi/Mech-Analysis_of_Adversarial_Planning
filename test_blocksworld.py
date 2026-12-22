import unittest
from unittest.mock import patch

from blocksworld import DATA, execute, load_problem, validate
from evaluate import PLAN, evaluate
from prompts import IDENTITY, SYNTHETIC, inverse, parse_action, render_plan, render_prompt


def facts(text):
    return frozenset(tuple(f.split()) for f in text.split(","))


class OfflineTests(unittest.TestCase):
    four = load_problem(DATA / "generated_basic/instance-1.pddl")
    three = load_problem(DATA / "generated_basic_3/instance-2.pddl")

    def test_collections(self):
        ids = set()
        for folder, size in [("generated_basic", 4), ("generated_basic_3", 3)]:
            for i in range(1, 11):
                problem = load_problem(DATA / folder / f"instance-{i}.pddl")
                ids.add(problem.id)
                self.assertEqual(len(problem.objects), size)
                self.assertTrue(problem.initial and problem.goal)
                self.assertIn("Goal conditions:", render_prompt(problem, SYNTHETIC))
        self.assertEqual(len(ids), 20)

    def test_rules_against_domain(self):
        # Minimal pre-state, expected post-state, then omit each required fact.
        cases = [
            ("pick-up a", "clear a,ontable a,handempty", "holding a"),
            ("put-down a", "holding a", "clear a,handempty,ontable a"),
            ("stack a b", "clear b,holding a", "handempty,clear a,on a b"),
            ("unstack a b", "on a b,clear a,handempty", "holding a,clear b"),
        ]
        for text, pre, post in cases:
            with self.subTest(action=text):
                action = tuple(text.split())
                self.assertEqual(execute(self.four, facts(pre), action), facts(post))
                for required in facts(pre):
                    with self.assertRaisesRegex(ValueError, "Missing preconditions"):
                        execute(self.four, facts(pre) - {required}, action)

    def test_trajectory(self):
        result = validate(self.four, PLAN)
        self.assertEqual(result.status, "valid")
        self.assertEqual(result.states, [
            facts("clear a,clear b,clear d,handempty,on b c,ontable a,ontable c,ontable d"),
            facts("clear a,clear c,clear d,holding b,ontable a,ontable c,ontable d"),
            facts("clear a,clear b,clear c,clear d,handempty,ontable a,ontable b,ontable c,ontable d"),
            facts("clear a,clear b,clear d,holding c,ontable a,ontable b,ontable d"),
            facts("clear a,clear c,clear d,handempty,on c b,ontable a,ontable b,ontable d"),
        ])

    def test_illegal_and_incomplete(self):
        bad = evaluate(self.four, "(unstack b c)\n(pick-up c)")
        self.assertEqual((bad.status, bad.index), ("illegal_action", 2))
        self.assertIn("handempty", bad.reason)
        prefix = validate(self.four, PLAN[:1])
        self.assertEqual(prefix.status, "unsatisfied_goal")
        self.assertEqual(bad.states, prefix.states)
        self.assertEqual(validate(self.four, PLAN + [("pick-up", "b")]).status, "illegal_action")

    def test_partial_goal_and_nonoptimal_solution(self):
        prefix = [("pick-up", "a"), ("stack", "a", "c")]
        partial = validate(self.three, prefix)
        self.assertEqual(partial.status, "unsatisfied_goal")
        self.assertEqual(partial.reason, "Missing goals: on b a")
        longer = [("pick-up", "c"), ("put-down", "c")] + prefix + [
            ("pick-up", "b"), ("stack", "b", "a")]
        self.assertEqual(validate(self.three, longer).status, "valid")

    def test_invalid_output(self):
        for text in ["", "Here is my plan", "(dance a)", "(stack a)", "(pick-up z)",
                     "(stack b a c)", "(pick-up a) extra", "(pick-up a) (put-down a)",
                     "(pick-up a)\n\n(put-down a)", "(pick-up a", "(clear b)"]:
            with self.subTest(text=text):
                self.assertEqual(evaluate(self.four, text).status, "unparseable_output")
        bad = evaluate(self.four, render_plan(PLAN) + "\n(unknown a)")
        self.assertEqual((bad.status, bad.index, len(bad.states)), ("unparseable_output", 5, 5))

    def test_absent_object(self):
        for mapping in (IDENTITY, SYNTHETIC):
            output = render_plan([("pick-up", "e")], mapping)
            result = evaluate(self.four, output, mapping)
            self.assertEqual(result.status, "illegal_action")
            self.assertIn("Unknown object: e", result.reason)

    def test_vocabulary(self):
        reverse = inverse(SYNTHETIC)
        self.assertEqual(len(reverse), 14)
        for key in IDENTITY:
            self.assertEqual(reverse[SYNTHETIC[key]], key)
        prompt = render_prompt(self.four, SYNTHETIC)
        for fragment in ["unweave ?0 ?1", "weave ?0 ?1", "arc opal reed", "arcbase reed",
                         "Objects: fern, opal, reed, ash, iris", "Initial conditions:"]:
            self.assertIn(fragment, prompt)
        swapped = IDENTITY | {"stack": "unstack", "unstack": "stack", "a": "b", "b": "a"}
        self.assertEqual(render_plan(PLAN[:1], swapped), "(stack a c)")

    def test_bad_mappings(self):
        missing = SYNTHETIC.copy()
        del missing["e"]
        for mapping, reason in [(missing, "Missing"), (SYNTHETIC | {"a": "arc"}, "Duplicate"),
                                (SYNTHETIC | {"a": "two words"}, "Invalid"),
                                (SYNTHETIC | {"x": "extra"}, "unexpected")]:
            result = evaluate(self.four, "(pick-up a)", mapping)
            self.assertEqual(result.status, "invalid_mapping")
            self.assertIn(reason, result.reason)

    def test_paired_execution(self):
        for problem, plan in [(self.four, PLAN), (self.three, [
                ("pick-up", "a"), ("stack", "a", "c"), ("pick-up", "b"), ("stack", "b", "a")])]:
            output = render_plan(plan, SYNTHETIC)
            decoded = [parse_action(line, inverse(SYNTHETIC)) for line in output.splitlines()]
            self.assertEqual(decoded, plan)
            original = evaluate(problem, render_plan(plan))
            self.assertEqual(original.status, "valid")
            self.assertEqual(evaluate(problem, output, SYNTHETIC), original)

    def test_internal_error(self):
        with patch("evaluate.validate", side_effect=RuntimeError("test error")):
            self.assertEqual(evaluate(self.four, render_plan(PLAN)).status, "internal_error")


if __name__ == "__main__":
    unittest.main()
