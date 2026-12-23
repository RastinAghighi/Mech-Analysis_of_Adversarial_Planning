"""Cross-check a fixed suite with an explicitly supplied trusted VAL executable."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from blocksworld import DATA, load_problem, validate
from evaluate import PLAN
from mock_planner import solve
from prompts import SYNTHETIC, inverse, parse_action, render_plan
from random_swapper import load


def cases():
    four = DATA/"generated_basic/instance-1.pddl"
    three = DATA/"generated_basic_3/instance-2.pddl"
    yield "optimal", four, PLAN, "valid"
    yield "nonoptimal", four, [("pick-up", "a"), ("put-down", "a")] + PLAN, "valid"
    yield "covered pickup", four, [("pick-up", "c")], "illegal_action"
    yield "blocked stack", four, [("pick-up", "a"), ("stack", "a", "c")], "illegal_action"
    yield "wrong unstack", four, [("unstack", "a", "d")], "illegal_action"
    yield "occupied hand", four, [PLAN[0], ("pick-up", "d")], "illegal_action"
    yield "incomplete", four, PLAN[:-1], "unsatisfied_goal"
    yield "goal undone", four, PLAN + [("unstack", "c", "b")], "unsatisfied_goal"
    yield "partial conjunction", three, [("pick-up", "a"), ("stack", "a", "c")], "unsatisfied_goal"
    yield "complete conjunction", three, solve(load_problem(three)), "valid"
    for label, mapping in [("synthetic", SYNTHETIC), ("random", next(iter(load().values()))["mapping"])]:
        lines = render_plan(PLAN, mapping).splitlines()
        yield label+" reversed", four, [parse_action(s, inverse(mapping)) for s in lines], "valid"


def verdict(code, output):
    markers = {(0, "Plan valid"): "valid", (1, "Plan failed to execute"): "illegal_action",
               (1, "Goal not satisfied"): "unsatisfied_goal"}
    matches = [v for (rc, text), v in markers.items() if code == rc and text in output.splitlines()]
    if len(matches) != 1:
        raise RuntimeError(f"Unrecognized VAL output (exit {code}): {output}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, required=True)
    exe = parser.parse_args().val.resolve(strict=True)
    with tempfile.TemporaryDirectory() as folder:
        planfile = Path(folder)/"test.plan"
        for label, path, plan, expected in cases():
            local = validate(load_problem(path), plan).status
            planfile.write_text(render_plan(plan)+"\n", encoding="ascii")
            result = subprocess.run([exe, DATA/"generated_domain.pddl", path, planfile],
                                    capture_output=True, text=True, timeout=30)
            remote = verdict(result.returncode, result.stdout + "\n" + result.stderr)
            print(label, expected, local, remote)
            if expected != local or remote != expected:
                raise SystemExit(f"Disagreement: {label}")
    print("All fixed cases agreed with VAL.")


if __name__ == "__main__":
    main()
