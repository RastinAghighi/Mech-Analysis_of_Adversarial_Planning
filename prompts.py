"""Shared zero-shot renderer and strict, token-based vocabulary translation."""
import re
from blocksworld import OBJECTS, PREDICATES, RULES

IDENTITY = {key: key for key in (*RULES, *PREDICATES, *OBJECTS)}
# Handwritten synthetic test fixture. No training or attack selection.
SYNTHETIC = {
    "pick-up": "drift", "put-down": "settle", "stack": "weave", "unstack": "unweave",
    "on": "arc", "ontable": "arcbase", "clear": "mist", "holding": "echo",
    "handempty": "still", "a": "fern", "b": "opal", "c": "reed", "d": "ash", "e": "iris",
}
TOKEN = r"[A-Za-z][A-Za-z0-9_-]*"


def inverse(mapping):
    if not isinstance(mapping, dict):
        raise ValueError("Expected a vocabulary dictionary")
    missing = IDENTITY.keys() - mapping.keys()
    extra = mapping.keys() - IDENTITY.keys()
    if missing or extra:
        raise ValueError(f"Missing symbols: {sorted(missing)}, unexpected: {list(extra)}")
    reverse = {}
    for key, value in mapping.items():
        if not isinstance(value, str) or not re.fullmatch(TOKEN, value):
            raise ValueError(f"Invalid single token for {key}: {value!r}")
        if value in reverse:
            raise ValueError(f"Duplicate {value!r} for {reverse[value]} and {key}")
        reverse[value] = key
    return reverse


def render_prompt(problem, mapping=IDENTITY):
    inverse(mapping)

    def names(keys):
        return ", ".join(mapping[k] for k in keys)

    def facts(forms, variables):
        return ", ".join(" ".join([mapping[p], *(variables[x] for x in args)])
                         for p, *args in forms)

    lines = [
        "Symbolic vocabulary",
        "Actions: " + names(RULES), "Predicates: " + names(PREDICATES),
        "Objects: " + names(OBJECTS), "",
        "Task description",
        "I am playing with a set of objects. The actions below use ?0 and ?1 as variables.",
        "Each action requires all listed conditions. Other facts remain unchanged.",
    ]
    for action, rule in RULES.items():
        variables = {x: f"?{i}" for i, x in enumerate(rule.parameters)}
        lines.extend([
            " ".join([mapping[action], *variables.values()]),
            "  Requires: " + facts(rule.requires, variables),
            "  Makes true: " + facts(rule.adds, variables),
            "  Makes false: " + facts(rule.deletes, variables),
        ])
    lines.extend([
        "", "Objects in this problem: " + names(problem.objects),
        "Initial conditions: " + facts(sorted(problem.initial), mapping),
        "Goal conditions: " + facts(sorted(problem.goal), mapping),
        "Give a plan that achieves all goal conditions using only objects in this problem.",
        "Return only one action per line as (ACTION OBJECT) or (ACTION OBJECT OBJECT).",
        "Use the exact case-sensitive names above. No numbering or commentary.",
    ])
    return "\n".join(lines)


def render_plan(plan, mapping=IDENTITY):
    inverse(mapping)
    return "\n".join("(" + " ".join(mapping[x] for x in action) + ")" for action in plan)


def parse_action(line, reverse):
    if not re.fullmatch(rf"\({TOKEN}(?:[ \t]+{TOKEN})+\)", line.strip()):
        raise ValueError(f"Malformed action: {line!r}")
    name, *objects = line.strip()[1:-1].split()
    action = reverse.get(name)
    if action not in RULES:
        raise ValueError(f"Unknown action: {name}")
    if len(objects) != len(RULES[action].parameters):
        raise ValueError(f"Wrong arity for {name}")
    for obj in objects:
        if reverse.get(obj) not in OBJECTS:
            raise ValueError(f"Unknown object token: {obj}")
    return (action, *(reverse[x] for x in objects))
