"""Local projections and paired R1 analysis. Never dispatches a request."""
import argparse
import csv
from decimal import Decimal
import json

from analyze import measurement
from analyze_base import aggregate, matched, pair_summary
from base_swapper import require
from extraction import compare, STRICT, FORMAT
import openrouter_r1 as r1
import pilot


def write_table(folder, name, rows, fields):
    with (folder/f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return ["| "+" | ".join(fields)+" |", "|"+"---|"*len(fields),
            *["| "+" | ".join("NA" if r[k] is None else str(r[k]) for k in fields)+" |" for r in rows]]


def projections(folder, jobs):
    _, prior, review = pilot.ledger(pilot.RESULTS, "live", "live")
    estimates = []
    for label, sample, count in [("smoke", jobs[:9], None), ("development", jobs, None),
                                 ("paper-size three conditions", jobs, 250)]:
        est, upper = r1.forecast(sample, pilot.bounds, count)
        estimates.append(dict(scope=label, requests=750 if count else len(sample), scenario_usd=est,
                              upper_usd=upper, cumulative_usd=prior+upper,
                              fits=not review and prior+upper <= pilot.BASE_CAP))
    # A fourth Sy-Sw condition has no observed prompts. Show an explicit length proxy.
    longest = max(pilot.bounds(b)[1] for _, _, b in jobs)
    mean_input = sum(pilot.bounds(b)[0] for _, _, b in jobs)/Decimal(len(jobs))
    limit = jobs[0][2]["max_tokens"]
    extra = r1.cost(longest, limit)*250
    estimates.append(dict(scope="Table 1 four conditions (proxy)", requests=1000,
                          scenario_usd=est+r1.cost(mean_input, min(limit, 1024))*250,
                          upper_usd=upper+extra, cumulative_usd=prior+upper+extra,
                          fits=not review and prior+upper+extra <= pilot.BASE_CAP))
    lines = ["# R1 proposed costs in USD", "", f"Recorded ledger {prior}. Existing ceiling {pilot.BASE_CAP}.",
             "Full scopes from scratch, not incremental resume costs. Use pilot.py --dry-run for remaining jobs.",
             "DeepInfra standard uncached rates: $0.50/M input, $2.15/M output. No free tier assumed.",
             "Scenario: ceil(prompt bytes / 3) + 32 framing, up to 1024 completion tokens.",
             "Upper: UTF-8 bytes + 256 framing, full output cap. Token estimates cannot guarantee an invoice.",
             "Paper-scale rows project observed class-mean inputs and observed class maxima respectively.",
             "Sy-Sw uses overall mean and longest observed input as proxies. Unseen vocabulary lengths are unbounded by this sample.",
             "Paper-scale rows are illustrative only. No such jobs or additional vocabularies are generated.", "",
             *write_table(folder, "costs", estimates, list(estimates[0])), "",
             "First request (no authorization header)", "", "~~~json", json.dumps(jobs[0][2], indent=2), "~~~"]
    (folder/"costs.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def report(mode, limit, policy=FORMAT):
    records = r1.cohort()
    jobs = list(r1.jobs(pilot.problems(), records, limit, r1.PROVIDER))
    experiment = f"r1-{limit}"
    run_id = pilot.identity(mode, jobs, experiment)
    folder = pilot.RESULTS/f"{mode}-{experiment}-analysis-{policy}"
    folder.mkdir(exist_ok=True)
    projections(folder, jobs)
    rows = pilot.read_rows(pilot.RESULTS/f"{mode}.{experiment}.jsonl")
    if not rows:
        print("No R1 records. Wrote projections only.", folder)
        return
    require(len(rows) <= len(jobs), "Too many R1 records")
    groups = {mid: [] for mid in records}
    for i, (row, (p, mid, body)) in enumerate(zip(rows, jobs), 1):
        expected = r1.metadata(run_id, records[mid], p, mid, body)
        expected.update(mode=mode, run_id=run_id, model=r1.MODEL, problem=p.id, request=body, condition=mid, attempt=i)
        require(all(row.get(k) == v for k, v in expected.items()), "Incompatible R1 record")
        outcomes = compare(row, p, records[mid]["mapping"])
        groups[mid].append(dict(measurement(row | outcomes[policy]), mapping_id=mid, ledger_usd=row["ledger_usd"],
                                policy=policy, strict_status=row["status"], format_status=outcomes[FORMAT]["status"],
                                reported_usd=row["reported_usd"], serving_provider=row["serving_provider"]))
    original = groups["original-v1"]
    # A rotated partial group may lack its control until a later request.
    available = {r["problem"] for r in original}
    comparisons = {}
    for mid, group in list(groups.items())[1:]:
        pairs = matched([r for r in group if r["problem"] in available], original)
        comparisons[mid] = pair_summary(pairs, 20)
    details = [r for group in groups.values() for r in group]
    write_table(folder, "attempts", details, list(details[0]))
    for prefix in ("random-", "hf-"):
        groups[prefix+"pooled"] = [r for k in records if k.startswith(prefix) for r in groups[k]]
    summary = []
    for mid, group in groups.items():
        values = aggregate(group)
        summary.append(dict(condition=mid, **{k: values[k] for k in (
            "attempts", "valid", "illegal_action", "unsatisfied_goal", "truncated", "unparseable_output",
            "empty_answer", "refused", "infrastructure", "invalid_mapping", "success", "correctness",
            "reasoning_n", "reasoning_mean", "latency_mean")},
            ledger_usd=sum(Decimal(r["ledger_usd"]) for r in group)))
    title = "MOCK · scripted responses, no real model measurements" if mode == "mock" else "LIVE · R1"
    lines = [f"# {title} ({policy})", "", "Success = valid / attempts. Correctness = valid / interpretable plans.",
             "Means use reported values only. Latency in seconds. Ledger includes uncertain reservations.",
             "Pairs use the same problem and original control. Counts are out of 20 possible pairs per mapping.",
             "Truncation censors lengths. Both-valid pairs are selected. Pooled groups reuse the same problems.", "",
             *write_table(folder, "summary", summary, list(summary[0]))]
    (folder/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    (folder/"paired.json").write_text(json.dumps(comparisons, indent=2)+"\n", encoding="utf-8")
    print(folder, len(rows), "attempts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--policy", choices=[STRICT, FORMAT], default=FORMAT)
    parser.add_argument("--max-tokens", type=int, default=8192)
    args = parser.parse_args()
    report("mock" if args.mock else "live", args.max_tokens, args.policy)
