"""DeepSeek paired pilot. Dry run by default. One cumulative live ceiling."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue
from collections import Counter
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import os
import re
from pathlib import Path

from blocksworld import DATA, load_problem
from comparison import display, summarize
from deepseek import FLASH, RATES, attempt, costs, live_transport, payload
import base_swapper as base
import openrouter_r1 as r1
from prompts import IDENTITY, SYNTHETIC, render_prompt

RESULTS = Path(__file__).parent / "results"
MAPPINGS = {"original": IDENTITY, "synthetic": SYNTHETIC}
CAP = Decimal("1.00")
BASE_CAP = Decimal("1.50")
R1_PROPOSAL = Decimal("4.50")


def models_for(model):
    if model == "all":
        return tuple(RATES)
    if model not in RATES:
        raise ValueError("Unknown model")
    return (model,)


def problems():
    for i in range(1, 11):
        for folder in ("generated_basic", "generated_basic_3"):
            yield load_problem(DATA / folder / f"instance-{i}.pddl")


def jobs(limit=3072, model="all"):
    models = models_for(model)
    for problem in problems():
        for model in models:
            for condition, mapping in MAPPINGS.items():
                prompt = render_prompt(problem, mapping)
                yield problem, condition, payload(model, prompt, limit)


def bounds(body):
    size = len(body["messages"][0]["content"].encode("utf-8"))
    return (size+2)//3 + 32, size + 256


def maximum(body):
    if body["model"] == r1.MODEL:
        return r1.cost(bounds(body)[1], body["max_tokens"])
    return costs(body["model"], bounds(body)[1], body["max_tokens"])["peak"]


def preview(selected, experiment, previous, completed, budget, review):
    remaining = selected[completed:]
    print("Experiment:", experiment or "default", "| completed:", completed, "| pending:", len(remaining))
    first = selected[0][2]
    expected = sum(bounds(b)[0] for _, _, b in remaining)
    upper = sum(bounds(b)[1] for _, _, b in remaining)
    typical = min(first["max_tokens"], 1024)
    print("DRY RUN | no dispatch | development fixtures")
    print("Problems:", ", ".join(dict.fromkeys(p.id for p, _, _ in selected)))
    print("Models:", *dict.fromkeys(b["model"] for _, _, b in selected),
          "| conditions:", *dict.fromkeys(c for _, c, _ in selected), "| requests:", len(selected))
    print("Settings:", json.dumps({k: v for k, v in first.items() if k not in ("model", "messages")}))
    print("Estimated input/output tokens:", expected, typical*len(remaining))
    print("Conservative input/output tokens:", upper, first["max_tokens"]*len(remaining))
    if first["model"] == r1.MODEL:
        print("DeepInfra uncached estimated USD", sum(r1.cost(bounds(b)[0], typical) for _, _, b in remaining))
    else:
        for period in ("off_peak", "peak"):
            value = sum(costs(b["model"], bounds(b)[0], typical)[period] for _, _, b in remaining)
            print(period, "estimated USD", value)
    additional = sum((maximum(b) for _, _, b in remaining), Decimal(0))
    print("Previous live peak ledger USD", previous)
    print("Additional conservative maximum USD", additional)
    print("Cumulative maximum USD", previous + additional, "of", budget)
    print("Remaining USD now", budget-previous, "| after maximum", budget-previous-additional)
    if review or previous + additional > budget:
        print("Review required" if review else "Budget insufficient for all pending requests")
    else:
        print("All pending requests fit the specified ceiling.")
    print("Uncached estimates only. No invoice guarantee.")


def encode(obj):
    return json.dumps(obj, default=str, sort_keys=True, allow_nan=False)


def persist(file, obj):
    file.write(encode(obj) + "\n")
    file.flush()
    os.fsync(file.fileno())


def stem_for(mode, experiment):
    if experiment is None:
        return mode
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", experiment):
        raise ValueError("Use 1-48 lowercase letters, digits, underscores or hyphens, starting alphanumeric")
    return f"{mode}.{experiment}"


def read_rows(path):
    rows = []
    if path.exists():
        with path.open(encoding="utf-8") as file:
            for line in file:
                if not line.endswith("\n"):
                    raise ValueError("Incomplete ledger line. Review before resuming.")
                rows.append(json.loads(line))
    return rows


def ledger(root, mode, stem):
    # Sum journal rows once, never add the summaries or pending files.
    stems = {stem}
    if mode == "live":
        stems.add("live")
        stems.update(f.name[:-6] for f in root.glob("live.*.jsonl"))
        stems.update(f.name[:-13] for f in root.glob("live.*-summary.json"))
    spent, review, current = Decimal(0), False, []
    seen = set()
    for name in sorted(stems):
        rows = read_rows(root / f"{name}.jsonl")
        summary = root / f"{name}-summary.json"
        if summary.exists() and json.loads(summary.read_text(encoding="utf-8"))["attempts"] > len(rows):
            raise ValueError("Ledger shorter than prior summary. Review before resuming.")
        if name == stem:
            current = rows
        for index, row in enumerate(rows, 1):
            key = (row["run_id"], row["attempt"])
            charge = Decimal(row["ledger_usd"])
            if (key in seen or row["mode"] != mode or row["attempt"] != index
                    or not charge.is_finite() or charge < 0
                    or stem_for(mode, row.get("experiment")) != name):
                raise ValueError("Duplicate or inconsistent ledger. Review before resuming.")
            seen.add(key)
            spent += charge
            review |= row["review"]
    return current, spent, review


def identity(mode, all_jobs, experiment):
    signature = [mode, "day2-v1", RATES, MAPPINGS,
                 [(p.id, c, b) for p, c, b in all_jobs]]
    if experiment is not None:
        signature.append(experiment)
    return mode + "-" + sha256(encode(signature).encode()).hexdigest()[:16]


def settle(entry, result, order, router):
    reserve = entry["reserved_usd"]
    price = result["cost_usd"]
    if router:
        charge, review = r1.charge(result, reserve)
    else:
        charge = price["peak"] if price else reserve
        review = price is None or charge > reserve
    review = review or result["status"] in {
        "api_error", "internal_error", "malformed_response", "invalid_mapping"}
    return dict(entry, **result, ledger_usd=charge, review=review, completion_order=order)


def dispatch(log, journal, rows, spent, budget, concurrency, count, reservation, perform, router, review=False):
    """Single writer. Caller owns the exclusive pending log through summary persistence."""
    stop = "review required" if review else "complete"
    cursor = order = len(rows)
    ready = SimpleQueue()
    active = {}
    buffered = {}
    interrupted = None
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        while active or (cursor < count and stop == "complete"):
            if (stop == "complete" and cursor < count
                    and len(active) < concurrency and ready.empty()):
                entry = reservation(cursor)
                held = sum(e["reserved_usd"] for e in active.values())
                if spent + held + entry["reserved_usd"] <= budget:
                    persist(log, entry)
                    if not ready.empty():
                        # Process incidents arriving during fsync before dispatch.
                        persist(log, {"not_submitted": cursor+1})
                        continue
                    future = pool.submit(perform, cursor)
                    active[future] = entry
                    future.add_done_callback(ready.put)
                    cursor += 1
                    continue
                if not active:
                    stop = "budget stop before dispatch"
                    break
            future = ready.get()
            order += 1
            entry = active.pop(future)
            if future.exception() is not None:
                # Keep the unresolved reservation and collect already dispatched peers.
                interrupted = future.exception()
                stop = "review required"
                continue
            row = settle(entry, future.result(), order, router)
            persist(log, {"settled": row})
            spent += row["ledger_usd"]
            if row["review"]:
                stop = "review required"
            # Keep the original contiguous journal contract for all consumers.
            buffered[row["attempt"]] = row
            if len(rows)+1 in buffered:
                with journal.open("a", encoding="utf-8") as file:
                    while len(rows)+1 in buffered:
                        next_row = buffered.pop(len(rows)+1)
                        persist(file, next_row)
                        rows.append(next_row)
    if interrupted is not None:
        raise interrupted
    return spent, stop


def run(mode, count, limit, budget, root=RESULTS, transport=None, model="all", experiment=None, provider=None,
        concurrency=1):
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("Concurrency must be a positive integer")
    if mode not in ("mock", "live", "dry-run") or not 1 <= count <= 20 or limit < 1:
        raise ValueError("Invalid pilot settings")
    is_base = experiment == base.EXPERIMENT
    router = model == r1.MODEL
    if router and experiment != f"r1-{limit}":
        raise ValueError(f"Use --experiment r1-{limit} for this R1 token limit")
    if not router and (provider or (experiment or "").startswith("r1-")):
        raise ValueError("Select the explicit OpenRouter R1 model")
    ceiling = BASE_CAP if is_base or router else CAP
    proposed = router and experiment == "r1-8192" and budget.is_finite() and budget == R1_PROPOSAL
    if not proposed and (not budget.is_finite() or not 0 < budget <= ceiling):
        raise ValueError(f"Budget must be positive and at most USD {ceiling}")
    if mode != "mock" and transport is not None:
        raise ValueError("Injected transports are for mock runs only")
    dry = mode == "dry-run"
    if dry:
        mode = "live"
    if router:
        models = (model,)
        cohort = r1.cohort()
        mappings = {mid: record["mapping"] for mid, record in cohort.items()}
        all_jobs = list(r1.jobs(problems(), cohort, limit, provider or r1.PROVIDER))
    else:
        models = models_for(model)
        all_jobs = list(jobs(limit, model))
        mappings = MAPPINGS
    if is_base:
        if model != FLASH or limit != 8192:
            raise ValueError("Base-Swapper requires --model deepseek-flash --max-tokens 8192")
        cohort = base.load_cohort()
        base.historical(all_jobs)
        all_jobs = list(base.build_jobs(all_jobs, cohort))
        mappings = {mid: record["mapping"] for mid, record in cohort.items()}
    width = len(models)*len(mappings)
    selected = all_jobs[:width*count]
    run_id = identity(mode, all_jobs, experiment)
    stem = stem_for(mode, experiment)
    journal = root / f"{stem}.jsonl"
    summary_path = root / f"{stem}-summary.json"
    pending = root / f"{mode}.pending"
    if pending.exists():
        raise ValueError(f"Unresolved reservation in {pending}. Review before resuming.")
    rows, spent, review = ledger(root, mode, stem)
    if experiment and summary_path.exists():
        prior = json.loads(summary_path.read_text(encoding="utf-8"))
        if prior["run_id"] != run_id:
            raise ValueError("Incompatible named experiment settings")
    if len(rows) > len(selected) and not dry:
        raise ValueError("Choose at least the previously attempted problem count")
    for row, (problem, condition, body) in zip(rows, all_jobs):
        if (row["run_id"], row["problem"], row["condition"], row["model"]) != (
                run_id, problem.id, condition, body["model"]):
            raise ValueError("Incompatible ledger or duplicate attempt. Review before resuming.")
        if is_base or router:
            expected = (r1.metadata(run_id, cohort[condition], problem, condition, body) if router
                        else base.metadata(run_id, cohort[condition], problem, body))
            if row["request"] != body or any(row.get(k) != v for k, v in expected.items()):
                raise ValueError("Incompatible evaluation identity")
    if dry:
        print("Run ID:", run_id, "| concurrency:", concurrency)
        return preview(selected, experiment, spent, min(len(selected), len(rows)), budget, review)
    root.mkdir(exist_ok=True, parents=True)

    def reservation(i):
        problem, condition, body = selected[i]
        reserve = maximum(body)
        entry = dict(run_id=run_id, mode=mode, attempt=i+1, problem=problem.id,
                     blocks=len(problem.objects), condition=condition, mapping_id=condition+"-v1",
                     model=body["model"], request=body, reserved_usd=reserve, budget_usd=budget)
        if experiment is not None:
            entry["experiment"] = experiment
        if is_base:
            entry.update(base.metadata(run_id, cohort[condition], problem, body))
        if router:
            entry.update(r1.metadata(run_id, cohort[condition], problem, condition, body))
            entry["serving_provider"] = None
            entry["reported_usd"] = None
        return entry

    def perform(i):
        problem, condition, body = selected[i]
        mapping = mappings[condition]
        options = {"router_account": r1.account} if router else {}
        if mode == "mock" and transport is None:
            from mock_planner import fixture
            number = i // width
            variant = list(mappings).index(condition)+1 if is_base else 0
            if router:
                variant = list(mappings).index(condition)
            respond = r1.mock_response if router else fixture
            ticks = iter([0, 1 + number/10 + (body["model"] == "deepseek-v4-pro") + variant/5])
            return attempt(problem, mapping, body,
                           lambda b: respond(problem, mapping, number, b, variant), ticks.__next__, **options)
        return attempt(problem, mapping, body, transport, **options)

    cursor = len(rows)
    if (mode == "live" and not review and cursor < len(selected)
            and spent + maximum(selected[cursor][2]) <= budget):
        transport = r1.live_transport() if router else live_transport()
    # One exclusive writer across experiments. An abnormal exit leaves the
    # reservation log in place, even if no journal prefix could be committed.
    with pending.open("x", encoding="utf-8") as log:
        latest, total, blocked = ledger(root, mode, stem)
        if latest != rows or total != spent or blocked != review:
            raise ValueError("Ledger changed during run. Stop and review concurrent writers.")
        spent, stop = dispatch(log, journal, rows, spent, budget, concurrency, len(selected),
                               reservation, perform, router, review)
        ids = list(dict.fromkeys(p.id for p, _, _ in selected))
        summary = dict(run_id=run_id, mode=mode, attempts=len(rows), planned=len(selected),
                       ledger_usd=spent, budget_usd=budget, stop=stop, problems=ids,
                       models={} if is_base or router else summarize(rows, ids, models))
        if is_base or router:
            summary["models"][model] = {mid: dict(Counter(r["status"] for r in rows if r["mapping_id"] == mid))
                                        for mid in mappings}
        if experiment is not None:
            summary["experiment"] = experiment
            summary["experiment_usd"] = sum((Decimal(r["ledger_usd"]) for r in rows), Decimal(0))
        summary_path.write_text(
            json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    pending.unlink()
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    for name in ("dry-run", "mock", "live"):
        modes.add_argument("--"+name, action="store_const", const=name, dest="mode")
    parser.add_argument("--model", choices=["all", *RATES, r1.MODEL], default="all")
    parser.add_argument("--provider", choices=[r1.PROVIDER])
    parser.add_argument("--experiment")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--problems", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--budget", help="Cumulative USD ceiling, mandatory for --live")
    args = parser.parse_args(argv)
    if not 1 <= args.problems <= 20 or args.max_tokens <= 0:
        parser.error("Use 1 to 20 problems and a positive token limit")
    if args.mode == "live" and args.budget is None:
        parser.error("--live requires an explicit --budget in USD")
    try:
        budget = Decimal(args.budget) if args.budget is not None else CAP
        summary = run(args.mode or "dry-run", args.problems, args.max_tokens, budget,
                      model=args.model, experiment=args.experiment, provider=args.provider, concurrency=args.concurrency)
        if summary is not None and (args.experiment == base.EXPERIMENT or args.model == r1.MODEL):
            print("SYNTHETIC planner responses" if args.mode == "mock" else "Live planner")
            print(json.dumps(summary, default=str, indent=2))
        elif summary is not None:
            display(summary)
    except (ValueError, InvalidOperation, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
