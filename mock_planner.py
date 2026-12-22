"""Offline fixtures only. No solutions are added to request bodies."""
from collections import deque
from functools import cache
from itertools import permutations

from blocksworld import RULES, IllegalAction, execute
from deepseek import PRO
from prompts import SYNTHETIC, render_plan


@cache
def solve(problem):
    actions = [(name, *args) for name, rule in RULES.items()
               for args in permutations(problem.objects, len(rule.parameters))]
    queue = deque([(problem.initial, [])])
    seen = {problem.initial}
    while queue:
        state, plan = queue.popleft()
        if problem.goal <= state:
            return plan
        for action in actions:
            try:
                next_state = execute(problem, state, action)
            except IllegalAction:
                continue
            if next_state not in seen:
                seen.add(next_state)
                queue.append((next_state, plan + [action]))
    raise ValueError(problem.id)


def fixture(problem, mapping, number, body, variant=0):
    pro = body["model"] == PRO
    synthetic = mapping == SYNTHETIC
    case = (number + 3*synthetic + 5*pro + 3*variant) % 20
    plan = solve(problem)
    text = render_plan(plan, mapping)
    stop = "stop"
    if case in (1, 4, 7) or (synthetic and case == 12) or (variant and 12 <= case < 12+variant):
        text = render_plan([("put-down", "a")], mapping)
    elif case in (2, 5):
        text = render_plan(plan[:-1], mapping)
    elif case == 6:
        text += "\nDone."
    elif case == 8:
        stop = "length"
    elif case == 9:
        text = ""
    elif case == 10:
        stop, text = "content_filter", None
    elif case == 11 and not pro:
        text = "No plan."
    inputs = 400 + 20*synthetic + number + 7*variant
    outputs = min(body["max_tokens"], 600 + 200*pro + 10*number + 100*variant)
    if stop == "length" or outputs == body["max_tokens"]:
        outputs, stop = body["max_tokens"], "length"
    hit = 128 if number % 2 else 0
    message = dict(content=text, reasoning_content="MOCK_PRIVATE_TRACE")
    usage = dict(prompt_tokens=inputs, completion_tokens=outputs, total_tokens=inputs+outputs,
                 prompt_cache_hit_tokens=hit, prompt_cache_miss_tokens=inputs-hit,
                 completion_tokens_details=dict(reasoning_tokens=max(0, outputs-50)))
    uid = f"{body['model']}-{number}-{int(synthetic)}"
    if variant:
        uid += f"-v{variant}"
    data = dict(id="mock-"+uid, model=body["model"], usage=usage,
                choices=[dict(message=message, finish_reason=stop)])
    return 200, data, "mock-request-"+uid
