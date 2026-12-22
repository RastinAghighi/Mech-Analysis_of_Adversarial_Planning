"""DeepSeek paired pilot. Dry run by default. One cumulative ledger per mode."""
import argparse
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import os
from pathlib import Path

from blocksworld import DATA, load_problem
from comparison import display, summarize
from deepseek import RATES, attempt, costs, live_transport, payload
from prompts import IDENTITY, SYNTHETIC, render_prompt

RESULTS = Path(__file__).parent / "results"
MAPPINGS = {"original": IDENTITY, "synthetic": SYNTHETIC}
CAP = Decimal("1.00")


def jobs(limit=3072):
    for i in range(1, 11):
        for folder in ("generated_basic", "generated_basic_3"):
            problem = load_problem(DATA / folder / f"instance-{i}.pddl")
            for model in RATES:
                for condition, mapping in MAPPINGS.items():
                    prompt = render_prompt(problem, mapping)
                    yield problem, condition, payload(model, prompt, limit)


def bounds(body):
    size = len(body["messages"][0]["content"].encode("utf-8"))
    return (size+2)//3 + 32, size + 256


def maximum(body):
    return costs(body["model"], bounds(body)[1], body["max_tokens"])["peak"]


def preview(selected):
    first = selected[0][2]
    expected = sum(bounds(b)[0] for _, _, b in selected)
    upper = sum(bounds(b)[1] for _, _, b in selected)
    typical = min(first["max_tokens"], 1024)
    print("DRY RUN | no dispatch | development fixtures")
    print("Problems:", ", ".join(dict.fromkeys(p.id for p, _, _ in selected)))
    print("Models:", *RATES, "| conditions:", *MAPPINGS, "| requests:", len(selected))
    print("Settings:", json.dumps({k: v for k, v in first.items() if k not in ("model", "messages")}))
    print("Estimated input/output tokens:", expected, typical*len(selected))
    print("Conservative input/output tokens:", upper, first["max_tokens"]*len(selected))
    for period in ("off_peak", "peak"):
        value = sum(costs(b["model"], bounds(b)[0], typical)[period] for _, _, b in selected)
        print(period, "estimated USD", value)
    print("Conservative maximum USD", sum(maximum(b) for _, _, b in selected))
    print("Uncached estimates only. No invoice guarantee.")


def encode(obj):
    return json.dumps(obj, default=str, sort_keys=True, allow_nan=False)


def persist(file, obj):
    file.write(encode(obj) + "\n")
    file.flush()
    os.fsync(file.fileno())


def run(mode, count, limit, budget, root=RESULTS, transport=None):
    if mode not in ("mock", "live") or not 1 <= count <= 20 or limit < 1:
        raise ValueError("Invalid pilot settings")
    if not budget.is_finite() or not 0 < budget <= CAP:
        raise ValueError("Budget must be positive and at most USD 1.00")
    if mode == "live" and transport is not None:
        raise ValueError("Injected transports are for mock runs only")
    all_jobs = list(jobs(limit))
    selected = all_jobs[:4*count]
    signature = [mode, "day2-v1", RATES, MAPPINGS,
                 [(p.id, c, b) for p, c, b in all_jobs]]
    run_id = mode + "-" + sha256(encode(signature).encode()).hexdigest()[:16]
    root.mkdir(exist_ok=True, parents=True)
    journal = root / f"{mode}.jsonl"
    summary_path = root / f"{mode}-summary.json"
    pending = root / f"{mode}.pending"
    if pending.exists():
        raise ValueError(f"Unresolved reservation in {pending}. Review before resuming.")
    rows = []
    ledger_size = journal.stat().st_size if journal.exists() else 0
    if journal.exists():
        with journal.open(encoding="utf-8") as file:
            for line in file:
                if not line.endswith("\n"):
                    raise ValueError("Incomplete ledger line. Review before resuming.")
                rows.append(json.loads(line))
    if summary_path.exists() and json.loads(summary_path.read_text(encoding="utf-8"))["attempts"] > len(rows):
        raise ValueError("Ledger shorter than prior summary. Review before resuming.")
    if len(rows) > len(selected):
        raise ValueError("Choose at least the previously attempted problem count")
    spent = Decimal(0)
    stop = "complete"
    for i, row in enumerate(rows):
        problem, condition, body = selected[i]
        if (row["run_id"], row["problem"], row["condition"], row["model"]) != (
                run_id, problem.id, condition, body["model"]):
            raise ValueError("Incompatible ledger or duplicate attempt. Review before resuming.")
        spent += Decimal(row["ledger_usd"])
        if row["review"]:
            stop = "review required"
    for i in range(len(rows), len(selected)):
        if stop != "complete":
            break
        problem, condition, body = selected[i]
        reserve = maximum(body)
        if spent + reserve > budget:
            stop = "budget stop before dispatch"
            break
        mapping = MAPPINGS[condition]
        if mode == "live" and transport is None:
            transport = live_transport()
        entry = dict(run_id=run_id, mode=mode, attempt=i+1, problem=problem.id,
                     blocks=len(problem.objects), condition=condition, mapping_id=condition+"-v1",
                     model=body["model"], request=body, reserved_usd=reserve, budget_usd=budget)
        with pending.open("x", encoding="utf-8") as file:
            if (journal.stat().st_size if journal.exists() else 0) != ledger_size:
                raise ValueError("Ledger changed during run. Stop and review concurrent writers.")
            persist(file, entry)
        if mode == "mock" and transport is None:
            from mock_planner import fixture
            number = i // 4
            ticks = iter([0, 1 + number/10 + (body["model"] == "deepseek-v4-pro")])
            result = attempt(problem, mapping, body,
                             lambda b: fixture(problem, mapping, number, b), ticks.__next__)
        else:
            result = attempt(problem, mapping, body, transport)
        price = result["cost_usd"]
        charge = price["peak"] if price else reserve
        review = price is None or charge > reserve or result["status"] in {
            "api_error", "internal_error", "malformed_response", "invalid_mapping"}
        row = dict(entry, **result, ledger_usd=charge, review=review)
        with journal.open("a", encoding="utf-8") as file:
            persist(file, row)
        ledger_size = journal.stat().st_size
        pending.unlink()
        rows.append(row)
        spent += charge
        if review:
            stop = "review required"
    ids = list(dict.fromkeys(p.id for p, _, _ in selected))
    summary = dict(run_id=run_id, mode=mode, attempts=len(rows), planned=len(selected),
                   ledger_usd=spent, budget_usd=budget, stop=stop, problems=ids,
                   models=summarize(rows, ids))
    summary_path.write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    for name in ("dry-run", "mock", "live"):
        modes.add_argument("--"+name, action="store_const", const=name, dest="mode")
    parser.add_argument("--problems", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--budget", help="Cumulative USD ceiling, mandatory for --live")
    args = parser.parse_args(argv)
    if not 1 <= args.problems <= 20 or args.max_tokens <= 0:
        parser.error("Use 1 to 20 problems and a positive token limit")
    if args.mode in (None, "dry-run"):
        preview(list(jobs(args.max_tokens))[:4*args.problems])
        return
    if args.mode == "live" and args.budget is None:
        parser.error("--live requires an explicit --budget in USD")
    try:
        budget = Decimal(args.budget) if args.budget is not None else CAP
        display(run(args.mode, args.problems, args.max_tokens, budget))
    except (ValueError, InvalidOperation, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
