"""Offline evaluation and a paired demonstration on PlanBench instance 1."""
from blocksworld import DATA, Result, describe, load_problem, validate
from prompts import IDENTITY, SYNTHETIC, inverse, parse_action, render_plan, render_prompt

PLAN = [("unstack", "b", "c"), ("put-down", "b"), ("pick-up", "c"), ("stack", "c", "b")]


def evaluate(problem, output, mapping=IDENTITY):
    initial = [problem.initial]
    try:
        try:
            reverse = inverse(mapping)
        except ValueError as error:
            return Result("invalid_mapping", initial, reason=str(error))
        if not isinstance(output, str) or not output.strip():
            return Result("unparseable_output", initial, reason="Expected a nonempty plan")
        plan = []
        for index, line in enumerate(output.strip().splitlines(), 1):
            try:
                plan.append(parse_action(line, reverse))
            except ValueError as error:
                prefix = validate(problem, plan)
                return Result("unparseable_output", prefix.states, index, str(error))
        return validate(problem, plan)
    except Exception as error:
        return Result("internal_error", initial, reason=f"{type(error).__name__}: {error}")


def demo():
    path = DATA / "generated_basic" / "instance-1.pddl"
    problem = load_problem(path)
    print(problem.id, path.read_text().strip(), sep="\n")
    results = []
    for label, mapping in [("Original", IDENTITY), ("Obfuscated", SYNTHETIC)]:
        if mapping is SYNTHETIC:
            print("\nSynthetic test mapping (handwritten, not learned)")
            for key, value in mapping.items():
                print(f"  {key} -> {value}")
        print(f"\n{label} prompt\n{render_prompt(problem, mapping)}")
        output = render_plan(PLAN, mapping)
        print(f"\n{label} plan\n{output}")
        result = evaluate(problem, output, mapping)
        results.append(result)
        for i, state in enumerate(result.states):
            print(f"S{i}: {describe(state)}")
        print(f"{label}: {result.status} {result.reason}".rstrip())
    if any(r.status != "valid" for r in results) or results[0].states != results[1].states:
        raise RuntimeError("Paired validation failed")
    print("Identical canonical trajectories: True")
    wrong = render_plan([PLAN[0], PLAN[2]])
    failure = evaluate(problem, wrong)
    print(f"\nIncorrect plan\n{wrong}\n{failure.status} at action {failure.index}: {failure.reason}")
    if failure.status != "illegal_action" or failure.index != 2:
        raise RuntimeError("Incorrect plan was not rejected as expected")


if __name__ == "__main__":
    demo()
