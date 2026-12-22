"""Read-only Base-Swapper comparison. Mock reports use only synthetic planner controls."""
import argparse
from collections import Counter
import csv
from difflib import SequenceMatcher
from itertools import combinations
import json
from statistics import mean, median

from analyze import diff, measurement, paired_stats, stats
import base_swapper as base
from blocksworld import RULES, PREDICATES, OBJECTS
from comparison import STATUSES, metrics
from deepseek import FLASH, PLANS, attempt
import pilot
from prompts import IDENTITY, SYNTHETIC

CONTROLS = {"original-v1": IDENTITY, "synthetic-v1": SYNTHETIC}


def lexical(mid, mapping, token_lengths=None):
    names = list(mapping.values())
    folded = sorted(s.casefold() for s in names)
    prefixes = Counter(s[:3] for s in folded if len(s) >= 3)
    chunks = Counter(chunk for s in folded for chunk in {s[i:i+3] for i in range(len(s)-2)})
    pairs = sorted(((SequenceMatcher(None, a, b, autojunk=False).ratio(), a, b)
                    for a, b in combinations(folded, 2)), reverse=True)
    tokens = [n for n in (token_lengths or {}).values() if n is not None]
    record = dict(mapping_id=mid, unique=len(set(names)), casefold_unique=len(set(folded)),
                  tokenizer_n=len(tokens), tokenizer_mean=mean(tokens) if tokens else None,
                  similarity=mean(p[0] for p in pairs),
                  repeated_prefix_names=sum(n for n in prefixes.values() if n > 1),
                  repeated_prefix_rate=sum(n for n in prefixes.values() if n > 1)/len(names),
                  overlaps=", ".join(f"{a}/{b} {s:.3f}" for s, a, b in pairs[:3]))
    for label, counts in (("prefixes", prefixes), ("trigrams", chunks)):
        record[label] = ", ".join(f"{s}:{n}" for s, n in sorted(counts.items()) if n > 1)
    for group, keys in (("all", mapping), ("action", RULES), ("predicate", PREDICATES), ("object", OBJECTS)):
        lengths = [len(mapping[k]) for k in keys]
        for fn in (mean, min, max):
            record[group+"_"+fn.__name__] = fn(lengths)
    return record


def ratio(x, y):
    return float(x/y) if x is not None and y else None


def aggregate(rows):
    keys = ("attempts valid illegal_action unsatisfied_goal truncations reasoning_n reasoning_mean "
            "reasoning_median reasoning_min reasoning_max reasoning_sd completion_mean reasoning_pct "
            "latency_mean latency_median off_peak_usd peak_usd").split()
    out = dict(zip(keys, stats(rows), strict=True))
    counts = Counter(r["status"] for r in rows)
    out.update({s: counts[s] for s in STATUSES})
    out["problems"] = len({r["problem"] for r in rows})
    out["infrastructure"] = sum(counts[k] for k in ("api_error", "malformed_response", "internal_error"))
    rates = metrics(rows)
    out.update(success=rates["observed"]["rate"], correctness=rates["planning"]["rate"],
               interpretable=rates["planning"]["d"], truncation_rate=rates["truncated"]["rate"])
    for field in ("prompt_tokens", "completion_tokens", "latency_s"):
        vals = [r[field] for r in rows if r[field] is not None]
        out[field+"_n"] = len(vals)
        if field == "prompt_tokens":
            out["prompt_mean"] = mean(vals) if vals else None
    for period in ("peak", "off_peak"):
        cost = out[period+"_usd"]
        out[period+"_per_valid"] = ratio(cost, out["valid"])
        out[period+"_per_attempt"] = ratio(cost, len(rows))
    return out


def relative(current, control, label):
    change = diff(control["success"], current["success"])
    values = {"success_pp": 100*change if change is not None else None,
              "reasoning_delta": diff(control["reasoning_mean"], current["reasoning_mean"])}
    for field in ("reasoning_mean", "latency_mean", "peak_per_attempt", "off_peak_per_attempt"):
        values[field+"_ratio"] = ratio(current[field], control[field])
    return {label+"_"+k: v for k, v in values.items()}


def matched(rows, controls):
    left = {r["problem"]: r for r in controls}
    right = {r["problem"]: r for r in rows}
    base.require(len(left) == len(controls) and len(right) == len(rows) and right.keys() <= left.keys(),
                 "Duplicate or unmatched problem identity")
    pairs = []
    for problem, b in right.items():
        a = left[problem]
        x, y = a["reasoning_tokens"], b["reasoning_tokens"]
        delta = diff(x, y)
        start, end = a["status"], b["status"]
        pairs.append(dict(mapping_id=b["mapping_id"], control=a["mapping_id"], problem=problem,
                          blocks=b["blocks"], before=start, after=end, control_tokens=x,
                          mapped_tokens=y, delta=delta, pct=100*delta/x if x and delta is not None else None,
                          valid=start == end == "valid", truncated="truncated" in (start, end),
                          interpretable=start in PLANS and end in PLANS))
    return pairs


def pair_summary(pairs, expected):
    transitions = Counter(p["before"]+" -> "+p["after"] for p in pairs)
    result = dict(matched=len(pairs), incomplete=expected-len(pairs),
                  excluded_planning=sum(not p["interpretable"] for p in pairs),
                  transitions=dict(transitions))
    for outcome, statuses in (("incorrect", ["illegal_action", "unsatisfied_goal"]),
                              ("truncated", ["truncated"]), ("format", ["unparseable_output", "empty_answer"])):
        result["valid_to_"+outcome] = sum(transitions["valid -> "+s] for s in statuses)
    for subset in ("all", "valid", "truncated"):
        group = [p for p in pairs if subset == "all" or p[subset]]
        fields = "n measured increased decreased equal median_delta mean_delta".split()
        values = dict(zip(fields, paired_stats(group), strict=True))
        percent = [p["pct"] for p in group if p["pct"] is not None]
        values.update(percent_n=len(percent), mean_pct=mean(percent) if percent else None,
                      median_pct=median(percent) if percent else None)
        result[subset] = values
    return result


def mock_controls(jobs):
    from mock_planner import fixture
    for i, (problem, condition, body) in enumerate(jobs):
        mapping = pilot.MAPPINGS[condition]
        clock = iter([0, 1+i//2/10])
        result = attempt(problem, mapping, body, lambda b: fixture(problem, mapping, i//2, b), clock.__next__)
        yield dict(mode="mock", problem=problem.id, blocks=len(problem.objects), model=FLASH,
                   condition=condition, mapping_id=condition+"-v1", request=body,
                   run_id="mock-controls-8192", **result)


def measurements(mode, cohort, root):
    jobs = list(pilot.jobs(8192, FLASH))
    controls = base.historical(jobs, root) if mode == "live" else list(mock_controls(jobs))
    planned = list(base.build_jobs(jobs, cohort))
    run_id = pilot.identity(mode, planned, base.EXPERIMENT)
    rows = pilot.read_rows(root / f"{mode}.{base.EXPERIMENT}.jsonl")
    base.require(len(rows) <= len(planned), "Unexpected extra evaluations")
    for r, (problem, mid, body) in zip(rows, planned):
        expected = base.metadata(run_id, cohort[mid], problem, body)
        expected.update(mode=mode, experiment=base.EXPERIMENT, run_id=run_id, model=FLASH,
                        problem=problem.id, condition=mid, request=body, blocks=len(problem.objects))
        base.require(all(r.get(k) == v for k, v in expected.items()), "Mismatched evaluation or mode")
    return [dict(measurement(r), mapping_id=r["mapping_id"], mode=mode, run_id=r["run_id"],
                 returned_model=r["returned_model"], evaluation_id=r.get("evaluation_id") or
                 base.digest([r["run_id"], r["mapping_id"], r["problem"], r["request"]]))
            for r in controls + rows]


def report(mode, root=pilot.RESULTS):
    cohort = base.load_cohort()
    rows = measurements(mode, cohort, root)
    vocab = [lexical(k, v) for k, v in CONTROLS.items()]
    vocab.extend(lexical(k, r["mapping"], r["replacement_tokens"]) for k, r in cohort.items())
    summaries, pairs, comparisons = [], [], []
    for blocks in ("all", 3, 4):
        groups = {k: [r for r in rows if r["mapping_id"] == k and blocks in ("all", r["blocks"])]
                  for k in [*CONTROLS, *cohort]}
        groups["pooled"] = [r for mid in cohort for r in groups[mid]]
        for mid, group in groups.items():
            stats_row = dict(mapping_id=mid, blocks=blocks, **aggregate(group))
            for control in CONTROLS:
                reference = groups[control]
                stats_row.update(relative(stats_row, aggregate(reference), control))
                if mid in cohort:
                    matched_rows = matched(group, reference)
                    if blocks == "all":
                        pairs.extend(matched_rows)
                    comparisons.append(dict(mapping_id=mid, control=control, blocks=blocks,
                                            **pair_summary(matched_rows, len(reference))))
            summaries.append(stats_row)
    folder = root / f"{mode}-base-comparison"
    folder.mkdir(exist_ok=True)
    def export(name, records, fields=None):
        with (folder / (name+".csv")).open("w", encoding="utf-8", newline="") as f:
            keys = fields or list(records[0])
            writer = csv.DictWriter(f, fieldnames=["planner_mode", *keys])
            writer.writeheader()
            writer.writerows(dict(r, planner_mode=mode) for r in records)

    export("evaluations", rows)
    export("summary", summaries)
    export("vocabulary", vocab)
    export("pairs", pairs, "mapping_id control problem blocks before after control_tokens mapped_tokens delta pct valid truncated interpretable".split())
    data = dict(mode=mode, generation_run=base.RUN, control_run=rows[0]["run_id"],
                returned_models=sorted({r["returned_model"] or "unknown" for r in rows}),
                outcomes=summaries, comparisons=comparisons, vocabulary=vocab)
    (folder/"summary.json").write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    markdown(folder, data)
    print(mode, "control rows 40 | Base-Swapper attempts", len(rows)-40, "|", folder)
    return data


def markdown(folder, data):
    label = ("MOCK · synthetic planner and synthetic control responses" if data["mode"] == "mock"
             else "LIVE · separate historical controls, exploratory comparison")
    lines = [f"# Base-Swapper · {label}", "",
             f"Mappings from {base.RUN}. Controls from {data['control_run']}. Flash, 8192 tokens.",
             "Returned model labels: " + ", ".join(data["returned_models"]) + ".",
             "The provider alias does not establish checkpoint identity. No randomized causal comparison.",
             "Pooled outcomes count up to 80 mapping/problem observations on 20 problems. Controls appear once each.",
             "Success and truncation use all attempts. Correctness uses valid, illegal and unmet-goal plans.",
             "Infrastructure includes API, malformed response and internal errors. Empty answers and refusals are separate.",
             "Means use reported values. SD is sample SD. Reasoning percent uses sums over rows reporting both counts.",
             "Cost per valid divides total estimated USD by valid count. Cost ratios compare mean cost per attempt.",
             "Rates are fractions. NA means unavailable. Deltas use the selected group minus the full control group of the same size stratum.",
             "Ratios divide group means by control means. For partial runs use matched tables to avoid unmatched case mix.", ""]
    def table(records, keys):
        def fmt(v):
            if v is None:
                return "NA"
            return f"{v:.4f}" if isinstance(v, float) else str(v)
        fields = keys.split()
        lines.extend(["| " + " | ".join(fields) + " |", "|"+"---|"*len(fields)])
        lines.extend("| " + " | ".join(fmt(r[k]) for k in fields) + " |" for r in records)
        lines.append("")

    for size in ("all", 3, 4):
        subset = [s for s in data["outcomes"] if s["blocks"] == size]
        lines.extend([f"## {size} blocks", ""])
        table(subset, "mapping_id attempts valid illegal_action unsatisfied_goal truncated unparseable_output empty_answer refused infrastructure success correctness truncation_rate")
        table(subset, "mapping_id prompt_mean completion_mean reasoning_mean reasoning_median reasoning_sd reasoning_min reasoning_max reasoning_pct latency_mean latency_median off_peak_usd peak_usd peak_per_valid")
        for control in CONTROLS:
            lines.extend([f"Relative to {control}", ""])
            keys = "success_pp reasoning_delta reasoning_mean_ratio latency_mean_ratio peak_per_attempt_ratio".split()
            table([dict(mapping_id=r["mapping_id"], **{k: r[control+"_"+k] for k in keys})
                   for r in subset if r["attempts"] and r["mapping_id"] != control],
                  "mapping_id " + " ".join(keys))
    mapped = [r for r in data["outcomes"] if r["blocks"] == "all" and r["mapping_id"].startswith("hf-")]
    if all(r["attempts"] == 20 for r in mapped):
        lines.extend(["## Separate descriptive orderings (mapping suffixes, ties have equal values)", ""])
        for key in ("correctness", "truncation_rate", "reasoning_mean", "latency_mean"):
            known = [r for r in mapped if r[key] is not None]
            ordered = sorted(known, key=lambda r: r[key], reverse=key != "correctness")
            lines.append(f"- {key} " + ", ".join(f"{r['mapping_id'][-4:]} ({r[key]:.4f})" for r in ordered))
        lines.append("")
    else:
        lines.extend(["Base-Swapper planner results incomplete or absent. No rankings.", ""])
    lines.extend(["## Matched problems", "",
                  "Mapped minus control. Percent change uses a positive control value. Measured pairs require both token counts.",
                  "Truncation censors lengths. Both-valid pairs are selected. Excluded planning pairs may still report usage.",
                  "Incomplete means a missing attempt. Incorrect means illegal or unmet goal. Format includes empty answers.",
                  "All transition counts and block-size splits are in summary.json. Per-problem changes are in pairs.csv.", ""])
    main = [p for p in data["comparisons"] if p["blocks"] == "all"]
    table(main, "mapping_id control matched incomplete excluded_planning valid_to_incorrect valid_to_truncated valid_to_format")
    table([dict(mapping_id=p["mapping_id"], control=p["control"], subset=k, **p[k])
           for p in main for k in ("all", "valid", "truncated")],
          "mapping_id control subset n measured increased decreased equal median_delta mean_delta mean_pct")
    lines.extend(["## Vocabulary", "",
                  "ASCII case-folded lexical comparison. Mean SequenceMatcher ratio over 91 lexicographically ordered pairs, autojunk off.",
                  "Prefixes are first three characters. Trigrams are contiguous three-character substrings, counted once per name.",
                  "Only patterns shared by multiple names are shown. Overlaps show the top three pairs. No semantic inference.", ""])
    table(data["vocabulary"], "mapping_id all_mean all_min all_max tokenizer_mean unique casefold_unique similarity repeated_prefix_names prefixes trigrams overlaps")
    table(data["vocabulary"], "mapping_id action_mean action_min action_max predicate_mean predicate_min predicate_max object_mean object_min object_max")
    (folder/"report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true", help="Use only synthetic planner results and controls")
    report("mock" if parser.parse_args().mock else "live")
