"""One paid R1 route with provider and price limits. No model or provider fallback."""
from decimal import Decimal
from http.client import HTTPSConnection
import os

import base_swapper
from deepseek import _exchange
from prompts import IDENTITY, render_prompt
import random_swapper

MODEL = "deepseek/deepseek-r1-0528"
PROVIDER = "deepinfra"
HOST = "openrouter.ai"
PATH = "/api/v1/chat/completions"
# Standard DeepInfra listing, USD per million. Ignore any cache or Flex discount.
INPUT, OUTPUT = Decimal("0.50"), Decimal("2.15")


def payload(prompt, limit, provider=PROVIDER):
    if provider != PROVIDER or not 1 <= limit <= 16384:
        raise ValueError("Reviewed route is deepinfra, local output range 1–16384")
    return dict(model=MODEL, messages=[dict(role="user", content=prompt)], stream=False,
                max_tokens=limit, temperature=0.6, top_p=0.95,
                provider=dict(only=[provider], order=[provider], allow_fallbacks=False,
                              require_parameters=True,
                              max_price=dict(prompt=float(INPUT), completion=float(OUTPUT), request=0)))


def live_transport():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ValueError("Explicit live R1 mode requires OPENROUTER_API_KEY")
    def post(body):
        conn = HTTPSConnection(HOST, timeout=300)
        try:
            return _exchange(conn, body, key, PATH)
        finally:
            conn.close()
    return post


def cost(inputs, outputs):
    return (INPUT*inputs + OUTPUT*outputs)/1_000_000


def account(record, data, body):
    provider = data.get("provider")
    record["serving_provider"] = provider if isinstance(provider, str) else None
    raw = data.get("usage")
    raw = raw if isinstance(raw, dict) else {}
    amount = raw.get("cost")
    if type(amount) in (int, float) and 0 <= amount < float("inf"):
        record["reported_usd"] = Decimal(str(amount))
    details = raw.get("cost_details")
    if isinstance(details, dict):
        record["cost_details"] = {k: v for k, v in details.items()
                                  if k.startswith("upstream_inference") and type(v) in (int, float)}
    usage = record["usage"]
    p, c = usage["prompt_tokens"], usage["completion_tokens"]
    if p is not None and c is not None and usage["total_tokens"] in (None, p+c):
        record["cost_usd"] = {"estimated": cost(p, c)}


def charge(result, reserve):
    estimate = (result.get("cost_usd") or {}).get("estimated")
    reported = result.get("reported_usd")
    unknown = estimate is None or reported is None
    amount = max(estimated for estimated in (estimate, reported, reserve if unknown else Decimal(0))
                 if estimated is not None)
    # Discounts are allowed. Even a below-reservation surcharge needs review.
    return amount, unknown or amount > reserve or reported > estimate


def cohort():
    records = {"original-v1": dict(mapping=IDENTITY, mode="original")}
    records.update(random_swapper.load())
    records.update(base_swapper.load_cohort())
    return records


def jobs(problems, records, limit, provider):
    names = list(records)
    if len(names) != 9:
        raise ValueError("Expected one original and four mappings per baseline")
    for i, problem in enumerate(problems):
        shift = i % len(names)
        for mid in names[shift:] + names[:shift]:
            yield problem, mid, payload(render_prompt(problem, records[mid]["mapping"]), limit, provider)


def metadata(run_id, record, problem, mid, body):
    fingerprint = base_swapper.digest(record["mapping"])
    source = {k: record[k] for k in ("mode", "run_id", "model_revision", "project_revision",
                                     "seed", "source", "sha256", "mapping") if k in record}
    return dict(mapping_id=mid, requested_provider=body["provider"]["only"][0],
                provenance=source, mapping_sha256=fingerprint, prompt_sha256=base_swapper.digest(body["messages"]),
                evaluation_id=base_swapper.digest([run_id, mid, fingerprint, problem.id, body]))


def mock_response(problem, mapping, number, body, variant):
    from mock_planner import fixture
    status, data, uid = fixture(problem, mapping, number, body, variant)
    data["provider"] = "DeepInfra"
    usage = data["usage"]
    usage["cost"] = float(cost(usage["prompt_tokens"], usage["completion_tokens"]))
    return status, data, uid


def forecast(selected, bounds, count=None):
    """Project paper-size stratum costs only. Never construct additional API jobs."""
    limit = selected[0][2]["max_tokens"]
    typical = min(limit, 1024)
    if count is None:
        return (sum(cost(bounds(b)[0], typical) for _, _, b in selected),
                sum(cost(bounds(b)[1], limit) for _, _, b in selected))
    estimate = maximum = Decimal(0)
    for prefix in ("original-", "random-", "hf-"):
        sizes = [bounds(b) for _, mid, b in selected if mid.startswith(prefix)]
        estimate += cost(sum(s[0] for s in sizes)/Decimal(len(sizes)), typical)*count
        maximum += cost(max(s[1] for s in sizes), limit)*count
    return estimate, maximum
