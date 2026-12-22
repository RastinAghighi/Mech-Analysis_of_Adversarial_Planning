"""Restricted reader and executor for the pinned PlanBench four-operator domain."""
from dataclasses import dataclass
from pathlib import Path
import re

DATA = Path(__file__).parent / "data"
OBJECTS = tuple("abcde")
PREDICATES = {"on": 2, "ontable": 1, "clear": 1, "holding": 1, "handempty": 0}
type Fact = tuple[str, ...]
type State = frozenset[Fact]


def read_form(path):
    """Read one parenthesized form from a trusted fixture."""
    stack = [[]]
    for token in re.findall(r"[()]|[^()\s]+", path.read_text(encoding="ascii").lower()):
        if token == "(":
            stack.append([])
        elif token == ")":
            if len(stack) == 1:
                raise ValueError(f"Unexpected ')' in {path}")
            form = stack.pop()
            stack[-1].append(form)
        else:
            stack[-1].append(token)
    if len(stack) != 1 or len(stack[0]) != 1:
        raise ValueError(f"Expected one balanced form in {path}")
    return stack[0][0]


@dataclass(frozen=True)
class Rule:
    parameters: tuple[str, ...]
    requires: tuple[Fact, ...]
    adds: tuple[Fact, ...]
    deletes: tuple[Fact, ...]


def read_rules():
    define, domain, requirements, predicates, *actions = read_form(DATA / "generated_domain.pddl")
    if (define != "define" or domain != ["domain", "blocksworld-4ops"]
            or requirements != [":requirements", ":strips"]
            or {p[0]: len(p)-1 for p in predicates[1:]} != PREDICATES):
        raise ValueError("Expected the canonical Blocks World domain")
    rules = {}
    for action in actions:
        tag, name, params, variables, pre, conditions, effect, effects = action
        if [tag, params, pre, effect, effects[0]] != [
                ":action", ":parameters", ":precondition", ":effect", "and"]:
            raise ValueError(f"Unsupported action schema: {name}")
        required = conditions[1:] if conditions[0] == "and" else [conditions]
        rules[name] = Rule(
            tuple(variables), tuple(map(tuple, required)),
            tuple(tuple(f) for f in effects[1:] if f[0] != "not"),
            tuple(tuple(f[1]) for f in effects[1:] if f[0] == "not"),
        )
    return rules


RULES = read_rules()


@dataclass(frozen=True)
class Problem:
    id: str
    objects: tuple[str, ...]
    initial: State
    goal: State


def load_problem(path: Path) -> Problem:
    define, header, domain, objects, initial, goal = read_form(path)
    if ([define, header[0], objects[0], initial[0], goal[0]] !=
            ["define", "problem", ":objects", ":init", ":goal"]
            or domain != [":domain", "blocksworld-4ops"] or len(goal) != 2
            or goal[1][0] != "and"):
        raise ValueError(f"Unsupported problem structure in {path}")
    names = tuple(objects[1:])
    if not names or len(set(names)) != len(names) or not set(names) <= set(OBJECTS):
        raise ValueError(f"Invalid object declarations in {path}")

    def facts(forms):
        for fact in forms:
            if (not fact or PREDICATES.get(fact[0]) != len(fact)-1
                    or not set(fact[1:]) <= set(names)):
                raise ValueError(f"Invalid fact {fact} in {path}")
        return frozenset(map(tuple, forms))

    return Problem(f"{path.parent.name}/{path.stem}", names,
                   facts(initial[1:]), facts(goal[1][1:]))


class IllegalAction(ValueError):
    """A plan step violates the domain or the instance object set."""


def execute(problem: Problem, state: State, action: Fact) -> State:
    if not action or action[0] not in RULES:
        raise IllegalAction(f"Unknown action: {action}")
    rule = RULES[action[0]]
    if len(action)-1 != len(rule.parameters):
        raise IllegalAction(f"Wrong arity for {action[0]}")
    for obj in action[1:]:
        if obj not in problem.objects:
            raise IllegalAction(f"Unknown object: {obj}")
    binding = dict(zip(rule.parameters, action[1:], strict=True))

    def ground(facts):
        return {(name, *(binding[x] for x in args)) for name, *args in facts}

    missing = ground(rule.requires) - state
    if missing:
        raise IllegalAction("Missing preconditions: " + describe(missing))
    return (state - ground(rule.deletes)) | ground(rule.adds)


def describe(facts):
    return ", ".join(" ".join(f) for f in sorted(facts))


@dataclass
class Result:
    status: str
    states: list[State]
    index: int | None = None  # One-based action number
    reason: str = ""


def validate(problem: Problem, plan: list[Fact]) -> Result:
    states = [problem.initial]
    for index, action in enumerate(plan, 1):
        try:
            states.append(execute(problem, states[-1], action))
        except IllegalAction as error:
            return Result("illegal_action", states, index, str(error))
    missing = problem.goal - states[-1]
    if missing:
        return Result("unsatisfied_goal", states, reason="Missing goals: " + describe(missing))
    return Result("valid", states)
