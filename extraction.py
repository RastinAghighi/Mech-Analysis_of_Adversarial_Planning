"""Derived evaluations only. The request journal always retains strict outcomes."""
import re

from blocksworld import describe
from deepseek import PLANS
from evaluate import evaluate
from prompts import IDENTITY, TOKEN, inverse, parse_action

STRICT = "strict-v1"
FORMAT = "format-v1"
FIELDS = ("status", "reason", "index", "canonical_plan", "extracted_plan", "states")


def normalize(answer):
    operations = []
    lines = []
    for number, line in enumerate(answer.splitlines(), 1):
        if not line.strip():
            operations.append(["blank", number])
            continue
        if line != line.strip():
            operations.append(["trim", number])
        lines.append((number, line.strip()))
    fence = "```"
    if (len(lines) >= 2 and re.fullmatch(fence + r"(?:[ \t]*[A-Za-z][\w+-]*)?", lines[0][1])
            and lines[-1][1] == fence):
        operations.append(["unwrap", lines[0][0], lines[-1][0]])
        lines = lines[1:-1]
    actions = []
    for number, line in lines:
        if re.fullmatch(rf"{TOKEN}(?:[ \t]+{TOKEN})*", line):
            operations.append(["parenthesize", number])
            line = "(" + line + ")"
        # Leave unsupported lines intact so strict parsing rejects the whole answer.
        actions.append(line)
    return "\n".join(actions), operations


def extract(problem, answer, mapping=IDENTITY, policy=FORMAT):
    if policy not in (STRICT, FORMAT):
        raise ValueError("Unknown extraction policy")
    operations = []
    if policy == FORMAT and isinstance(answer, str):
        answer, operations = normalize(answer)
    result = evaluate(problem, answer, mapping)
    lines = canonical = None
    if result.status in PLANS:
        lines = [line.strip() for line in answer.strip().splitlines()]
        reverse = inverse(mapping)
        canonical = [list(parse_action(line, reverse)) for line in lines]
    return dict(status=result.status, reason=result.reason, index=result.index,
                canonical_plan=canonical, extracted_plan=lines, states=[describe(s) for s in result.states],
                operations=operations, policy=policy)


def compare(row, problem, mapping):
    original = {key: row[key] for key in FIELDS}
    if row["status"] not in PLANS | {"unparseable_output"}:
        return {p: dict(original, policy=p, operations=[]) for p in (STRICT, FORMAT)}
    if row["finish_reason"] != "stop" or not row["raw_answer"]:
        raise ValueError("Missing completed final answer")
    outcomes = {p: extract(problem, row["raw_answer"], mapping, p) for p in (STRICT, FORMAT)}
    if any(outcomes[STRICT][k] != v for k, v in original.items()):
        raise ValueError(f"Strict replay mismatch at {row['run_id']} attempt {row['attempt']}")
    return outcomes
