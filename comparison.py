"""Paired development statistics. Rates are fractions, deltas percentage points."""
from collections import Counter
from decimal import Decimal
from statistics import mean, median

from deepseek import PLANS, RATES

CONDITIONS = ("original", "synthetic")
STATUSES = sorted(PLANS | {"invalid_mapping", "unparseable_output", "empty_answer",
                           "truncated", "refused", "api_error", "malformed_response", "internal_error"})


def rate(n, d):
    return {"n": n, "d": d, "rate": n/d if d else None}


def metrics(rows):
    counts = Counter(r["status"] for r in rows)
    plans = sum(counts[k] for k in PLANS)
    return dict(observed=rate(counts["valid"], len(rows)),
                planning=rate(counts["valid"], plans),
                format_ok=rate(plans, plans + counts["unparseable_output"] + counts["empty_answer"]),
                truncated=rate(counts["truncated"], len(rows)))


def summarize(rows, problems, models=RATES):
    report = {}
    for model in models:
        group = [r for r in rows if r["model"] == model]
        counts = Counter(r["status"] for r in group)
        by_key = {(r["problem"], r["condition"]): r["status"] for r in group}
        pairs = dict(SS=0, SF=0, FS=0, FF=0, excluded=0, incomplete=0)
        for problem in problems:
            statuses = [by_key.get((problem, c)) for c in CONDITIONS]
            if None in statuses:
                pairs["incomplete"] += 1
            elif not all(s in PLANS for s in statuses):
                pairs["excluded"] += 1
            else:
                pairs["".join("S" if s == "valid" else "F" for s in statuses)] += 1
        conditions = {c: metrics([r for r in group if r["condition"] == c]) for c in CONDITIONS}
        deltas = {}
        for metric in ("observed", "planning"):
            a, b = [conditions[c][metric]["rate"] for c in CONDITIONS]
            deltas[metric] = round(100*(b-a), 6) if None not in (a, b) else None
        eligible = sum(pairs[k] for k in ("SS", "SF", "FS", "FF"))
        deltas["paired_planning"] = 100*(pairs["FS"]-pairs["SF"])/eligible if eligible else None
        tokens = {}
        for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
            values = [r["usage"][key] for r in group if r["usage"][key] is not None]
            tokens[key] = dict(n=len(values), mean=mean(values) if values else None)
        times = [r["latency_s"] for r in group]
        costs = {}
        for period in ("off_peak", "peak"):
            total = None
            if group and all(r["cost_usd"] is not None for r in group):
                total = sum(Decimal(r["cost_usd"][period]) for r in group)
            costs[period] = dict(total=total, per_valid=total/counts["valid"]
                                 if total is not None and counts["valid"] else None)
        report[model] = dict(submitted=len(group), conditions=conditions, delta_pp=deltas,
                             counts={s: counts[s] for s in STATUSES}, pairs=pairs,
                             infrastructure=sum(counts[s] for s in ("api_error", "malformed_response",
                                                                     "internal_error")),
                             tokens=tokens, cost_usd=costs, overall=metrics(group),
                             mean_s=mean(times) if times else None,
                             median_s=median(times) if times else None)
    return report


def display(summary):
    def fmt(x):
        return "n/a" if x is None else f"{x:.3f}"

    def fraction(m):
        return f"{m['n']}/{m['d']} " + (f"({m['rate']:.1%})" if m["d"] else "(n/a)")

    print(summary["mode"], summary["run_id"], summary["stop"], "attempts", summary["attempts"])
    if summary["mode"] == "mock":
        print("Synthetic responses, usage and timing. Real spend USD 0.")
    print("Peak ledger USD", summary["ledger_usd"], "of", summary["budget_usd"])
    print("Observed and truncation / attempts. Planning / parsed plans. Format OK / normal stops.")
    print("Pairs original then synthetic, S valid, F illegal or goal unmet. Delta synthetic - original.")
    for model, m in summary["models"].items():
        print(model, "attempts", m["submitted"])
        for c, rates in m["conditions"].items():
            print(" ", c, " ".join(f"{k} {fraction(v)}" for k, v in rates.items()))
        print("  Delta pp", " ".join(f"{k} {fmt(v)}" for k, v in m["delta_pp"].items()))
        print("  Pairs", m["pairs"])
        print("  Counts", m["counts"], "infrastructure", m["infrastructure"])
        print("  Means", " ".join(f"{k} {fmt(v['mean'])} (n={v['n']})" for k, v in m["tokens"].items()))
        print("  Latency mean/median seconds", fmt(m["mean_s"]), fmt(m["median_s"]))
        for period, c in m["cost_usd"].items():
            print(" ", period, "USD total / valid",
                  *("n/a" if v is None else f"{v:.9f}" for v in c.values()))
