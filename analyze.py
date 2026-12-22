"""Read-only analysis of live pilot journals. Only derived tables and CSV are written."""
from collections import Counter
import csv
from decimal import Decimal
from statistics import mean, median, stdev

from deepseek import FLASH, PRO
from pilot import RESULTS, read_rows


def measurement(row):
    usage = row.get("usage") or {}
    price = row.get("cost_usd") or {}
    return dict(experiment=row.get("experiment", row["run_id"]), problem=row["problem"],
                blocks=row["blocks"], model=row["model"], condition=row["condition"],
                max_tokens=row["request"]["max_tokens"], prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"), reasoning_tokens=usage.get("reasoning_tokens"),
                latency_s=row.get("latency_s"), status=row["status"], truncated=row["status"] == "truncated",
                peak_usd=price.get("peak"), off_peak_usd=price.get("off_peak"))


def index(rows):
    result = {(r["model"], r["problem"], r["condition"]): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate model/problem/condition within experiment")
    return result


def diff(a, b):
    return b-a if a is not None and b is not None else None


def pairs(rows, model):
    lookup = index(rows)
    matched = []
    for (m, problem, condition), a in lookup.items():
        b = lookup.get((m, problem, "synthetic"))
        if m != model or condition != "original" or b is None:
            continue
        x, y = a["reasoning_tokens"], b["reasoning_tokens"]
        delta = diff(x, y)
        matched.append(dict(problem=problem, blocks=a["blocks"], original=x, synthetic=y,
                            delta=delta, pct=100*delta/x if x and delta is not None else None,
                            valid=a["status"] == b["status"] == "valid",
                            truncated=a["truncated"] or b["truncated"]))
    return matched


def paired_stats(group):
    values = [p["delta"] for p in group if p["delta"] is not None]
    return [len(group), len(values), sum(x > 0 for x in values), sum(x < 0 for x in values),
            values.count(0), median(values) if values else None, mean(values) if values else None]


def stats(rows):
    def values(key):
        return [r[key] for r in rows if r[key] is not None]

    reasoning = values("reasoning_tokens")
    c = Counter(r["status"] for r in rows)
    both = [r for r in rows if None not in (r["reasoning_tokens"], r["completion_tokens"])]
    denominator = sum(r["completion_tokens"] for r in both)
    share = 100*sum(r["reasoning_tokens"] for r in both)/denominator if denominator else None
    def total(key):
        return sum(map(Decimal, values(key))) if rows and len(values(key)) == len(rows) else None

    return [len(rows), c["valid"], c["illegal_action"], c["unsatisfied_goal"], c["truncated"],
            len(reasoning), *[f(reasoning) if reasoning else None for f in (mean, median, min, max)],
            stdev(reasoning) if len(reasoning) > 1 else None,
            mean(values("completion_tokens")) if values("completion_tokens") else None,
            share, *[f(values("latency_s")) if values("latency_s") else None for f in (mean, median)],
            total("off_peak_usd"), total("peak_usd")]


def table(columns, rows):
    def fmt(v):
        if v is None:
            return "NA"
        if isinstance(v, float):
            return f"{v:.2f}"
        return str(v)

    print("| " + " | ".join(columns) + " |")
    print("|" + "---|"*len(columns))
    for row in rows:
        print("| " + " | ".join(map(fmt, row)) + " |")
    print()


def compare(base, future):
    before, after = index(base), index(future)
    changes = []
    for key, a in before.items():
        if key[0] != FLASH or key not in after:
            continue
        b = after[key]
        if (a["max_tokens"], b["max_tokens"]) != (3072, 8192):
            raise ValueError("Expected Flash 3072 and 8192 budgets")
        if a["truncated"]:
            outcome = {"valid": "recovered", "truncated": "still truncated",
                       "illegal_action": "incorrect", "unsatisfied_goal": "incorrect"}.get(b["status"], "other")
        elif a["status"] == "valid":
            outcome = "unchanged valid" if b["status"] == "valid" else "lost valid"
        else:
            outcome = "other baseline"
        def cost_change(field):
            return Decimal(b[field])-Decimal(a[field]) if None not in (a[field], b[field]) else None
        changes.append([key[1], key[2], a["status"], b["status"], outcome,
                        diff(a["reasoning_tokens"], b["reasoning_tokens"]),
                        diff(a["latency_s"], b["latency_s"]), cost_change("off_peak_usd"),
                        cost_change("peak_usd")])
    return changes


def report(rows, future):
    print("# Recorded 3072-token pilot\n")
    print("R = reported reasoning tokens. SD is sample SD. R% uses summed reasoning / summed completion.")
    print("Latency in seconds. Estimated USD, no confirmed invoice. Missing values are NA.\n")
    groups, summaries, detail = [], [], []
    for model in (FLASH, PRO):
        label = "Flash" if model == FLASH else "Pro"
        matched = pairs(rows, model)
        for blocks in ("all", 3, 4):
            for condition in ("original", "synthetic"):
                group = [r for r in rows if r["model"] == model and r["condition"] == condition
                         and blocks in ("all", r["blocks"])]
                groups.append([label, blocks, condition, *stats(group)])
            for category in ("all", "valid", "truncated"):
                subset = [p for p in matched if blocks in ("all", p["blocks"])
                          and (category == "all" or p[category])]
                summaries.append([label, blocks, category, *paired_stats(subset)])
        for p in matched:
            d = p["delta"]
            detail.append([label, p["problem"], p["original"], p["synthetic"], d,
                           abs(d) if d is not None else None, p["pct"], p["truncated"]])
    table("Model Blocks Vocabulary N Valid Illegal Unmet Trunc R-n R-mean R-median Min Max SD Completion-mean R% Lat-mean Lat-median Off-USD Peak-USD".split(), groups)
    print("## Matched reasoning tokens\n")
    print("Synthetic minus original. Percentage change uses original as denominator. Valid requires two valid plans.")
    print("Truncated lengths are censored. They cannot reveal how many tokens would be required for success.")
    print("Restricting to valid pairs selects easier-to-complete cases and can bias the difference.\n")
    table("Model Blocks Subset Pairs Measured Increased Decreased Equal Median-delta Mean-delta".split(), summaries)
    table("Model Problem Original Synthetic Delta Absolute Change% Truncated".split(), detail)
    print("## Truncation overlap\n")
    overlap = []
    for cond in ("original", "synthetic", "either"):
        f, p = [{r["problem"] for r in rows if r["model"] == model and r["truncated"]
                 and cond in ("either", r["condition"])} for model in (FLASH, PRO)]
        overlap.extend([cond, label, len(ids), ", ".join(sorted(ids)) or "none"]
                       for label, ids in [("both", f & p), ("Flash only", f-p), ("Pro only", p-f)])
    table(["Vocabulary", "Models", "Count", "Problems"], overlap)
    print("## Flash 8192 versus 3072\n")
    if not future:
        print("No future attempts available. No recovery estimate.")
        return
    changes = compare(rows, future)
    print("Independent generations can vary even with identical limits. Deltas are 8192 minus 3072.\n")
    print("Matched", len(changes), "of", sum(r["model"] == FLASH for r in rows), "baseline attempts.\n")
    outcomes = ["recovered", "still truncated", "incorrect", "other", "lost valid", "unchanged valid", "other baseline"]
    table(["Vocabulary", *outcomes], [[c, *[sum(r[4] == o and c in ("all", r[1]) for r in changes)
                                         for o in outcomes]] for c in ("all", "original", "synthetic")])
    table("Problem Vocabulary Before After Outcome Delta-R Delta-s Delta-off-USD Delta-peak-USD".split(), changes)


def main():
    base = [measurement(r) for r in read_rows(RESULTS / "live.jsonl")]
    future = [measurement(r) for r in read_rows(RESULTS / "live.flash-8192.jsonl")]
    if not base or any(r["max_tokens"] != 3072 for r in base):
        raise ValueError("Expected original 3072-token pilot")
    if any(r["model"] != FLASH or r["max_tokens"] != 8192 for r in future):
        raise ValueError("Expected Flash-only 8192-token experiment")
    report(base, future)
    with (RESULTS / "measurements.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=base[0].keys())
        writer.writeheader()
        writer.writerows(base + future)


if __name__ == "__main__":
    main()

