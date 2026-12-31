"""One non-streaming DeepSeek request. Only live_transport reads a credential."""
from decimal import Decimal
from http.client import HTTPSConnection, HTTPException
import json
import os
from time import perf_counter

from blocksworld import describe
from evaluate import evaluate
from prompts import inverse, parse_action

HOST = "api.deepseek.com"
PATH = "/chat/completions"
FLASH, PRO = "deepseek-flash", "deepseek-v4-pro"
# Supplied 2026-12-21 USD per million, cached / uncached / output.
RATES = {
    FLASH: {"off_peak": ("0.003", "0.15", "0.60"), "peak": ("0.006", "0.30", "1.20")},
    PRO: {"off_peak": ("0.022", "0.66", "1.98"), "peak": ("0.044", "1.32", "3.96")},
}
PLANS = {"valid", "illegal_action", "unsatisfied_goal"}


def payload(model, prompt, limit):
    return dict(model=model, messages=[{"role": "user", "content": prompt}],
                thinking={"type": "enabled"}, reasoning_effort="high",
                max_tokens=limit, stream=False)


def costs(model, inputs, outputs, hits=0):
    estimates = {}
    for period, rates in RATES[model].items():
        cached, uncached, output = map(Decimal, rates)
        estimates[period] = (hits*cached + (inputs-hits)*uncached + outputs*output) / 1_000_000
    return estimates


def _exchange(conn, body, key, path=PATH):
    conn.request("POST", path, json.dumps(body).encode(),
                 {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    response = conn.getresponse()
    request_id = response.getheader("x-request-id")
    raw = response.read()
    if key.encode() in raw or key in (request_id or ""):
        return response.status, None, None
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    return response.status, data, request_id


def live_transport():
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ValueError("Live mode requires a nonempty DEEPSEEK_API_KEY without whitespace")

    def post(body):
        conn = HTTPSConnection(HOST, timeout=120)
        try:
            return _exchange(conn, body, key)
        finally:
            conn.close()
    return post


def usage_fields(data):
    usage = data.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    fields = {key: usage.get(key) for key in (
        "prompt_tokens", "completion_tokens", "total_tokens",
        "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")}
    details = usage.get("completion_tokens_details")
    if not isinstance(details, dict):
        details = {}
    fields["reasoning_tokens"] = details.get("reasoning_tokens", usage.get("reasoning_tokens"))
    return {k: v if type(v) is int and v >= 0 else None for k, v in fields.items()}


def estimate(model, usage):
    inputs, outputs = usage["prompt_tokens"], usage["completion_tokens"]
    hits, misses = usage["prompt_cache_hit_tokens"], usage["prompt_cache_miss_tokens"]
    if inputs is None or outputs is None or usage["total_tokens"] not in (None, inputs + outputs):
        return None
    if hits is None:
        hits = inputs - misses if misses is not None else 0
    if not 0 <= hits <= inputs or misses not in (None, inputs - hits):
        return None
    return costs(model, inputs, outputs, hits)


def attempt(problem, mapping, body, transport, clock=perf_counter, *, router_account=None):
    record = dict(http_status=None, request_id=None, completion_id=None, returned_model=None,
                  raw_answer=None, finish_reason=None, extracted_plan=None, canonical_plan=None,
                  states=None, index=None, usage=usage_fields({}), cost_usd=None)

    def finish(status, reason):
        # Keep the answer assessment separate from eligibility. Accounting
        # incidents still require review and cannot yield a scientific reward.
        if record.get("accounting_anomaly") and status in PLANS | {
                "unparseable_output", "empty_answer", "truncated", "refused"}:
            record.update(answer_status=status, answer_reason=reason)
            return dict(record, status="malformed_response", reason=record["accounting_anomaly"])
        return dict(record, status=status, reason=reason)

    start = clock()
    try:
        code, data, request_id = transport(body)
    except (OSError, HTTPException) as exc:
        return finish("api_error", type(exc).__name__) | {"latency_s": round(clock()-start, 6)}
    record.update(http_status=code, request_id=request_id, latency_s=round(clock()-start, 6))
    if not isinstance(data, dict):
        data = {}
    record["usage"] = usage_fields(data)
    for field, key in (("completion_id", "id"), ("returned_model", "model")):
        if isinstance(data.get(key), str):
            record[field] = data[key]
    if router_account is None:
        record["cost_usd"] = estimate(body["model"], record["usage"])
    else:
        router_account(record, data, body)
    if code != 200 or "error" in data:
        return finish("api_error", f"HTTP {code} or provider error")
    if router_account is not None:
        if record["returned_model"] != body["model"]:
            return finish("malformed_response", "Missing or substituted OpenRouter model")
        provider = record["serving_provider"]
        if provider and provider.casefold() not in body["provider"]["only"]:
            return finish("malformed_response", "Unexpected OpenRouter provider")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return finish("malformed_response", "Missing first choice")
    choice = choices[0]
    if router_account is not None and body.get("max_tokens")==32768:
        if len(choices)!=1 or "error" in choice:
            return finish("malformed_response","Unexpected choice count or provider error")
        if not record["cost_usd"] or record.get("reported_usd") is None:
            record.setdefault("accounting_anomaly","missing_or_invalid_charge")
        if not record.get("serving_provider") or not (record.get("completion_id") or "").strip():
            return finish("malformed_response","Missing provider or completion identity")
    stop, message = choice.get("finish_reason"), choice.get("message")
    record["finish_reason"] = stop if isinstance(stop, str) else None
    if not isinstance(message, dict):
        message = {}
    answer = message.get("content")
    if isinstance(answer, str):
        if router_account is not None and body.get("max_tokens")==32768 and any(
                tag in answer.lower() for tag in ("<think>", "</think>", "<reasoning>", "</reasoning>")):
            return finish("malformed_response","Unexpected reasoning markup in final channel")
        record["raw_answer"] = answer
    if stop == "length":
        return finish("truncated", "Generation limit reached")
    if stop in ("content_filter", "refusal") or message.get("refusal"):
        return finish("refused", "Provider refusal or filtering")
    if stop in ("insufficient_system_resource", "error"):
        return finish("api_error", stop)
    if stop != "stop" or "content" not in message or (answer is not None and not isinstance(answer, str)):
        return finish("malformed_response", "Unexpected finish reason or missing/invalid message content")
    if not answer or not answer.strip():
        return finish("empty_answer", "No final answer")
    try:
        result = evaluate(problem, answer, mapping)
        record.update(states=[describe(s) for s in result.states], index=result.index)
        if result.status in PLANS:
            lines = answer.strip().splitlines()
            reverse = inverse(mapping)
            record["extracted_plan"] = [line.strip() for line in lines]
            record["canonical_plan"] = [parse_action(line, reverse) for line in lines]
        return finish(result.status, result.reason)
    except Exception as exc:
        return finish("internal_error", type(exc).__name__)
