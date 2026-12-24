"""Descriptive within-case contrasts. No SFT export or selection."""
from collections import Counter,defaultdict
import json
from statistics import mean

from base_swapper import digest,require
from extraction import FORMAT,STRICT,compare
import reversal as rv
import sft

PAIRS = [("original",c) for c in ("full-4108","on-only","objects-only","actions-only")]
PAIRS.append(("full-4108","full-except-on"))


def stats(rows):
    legal = [r for r in rows if r.get("valid") is not None]
    counts = Counter(r["status"] for r in rows)
    labels = Counter(r["label"] for r in rows)
    complete = labels["complete_argument_reversal"]
    def avg(group,k):
        values = [r[k] for r in group if r.get(k) is not None]
        return mean(values) if values else None
    return dict(scheduled=len(rows),missing=counts["missing"],legal=len(legal),counts=counts,labels=labels,
                infrastructure=sum(counts[k] for k in sft.ERROR),failure=sum(counts[k] for k in sft.FAIL),
                reversal_scheduled=sft.rate(complete,len(rows)),reversal_legal=sft.rate(complete,len(legal)),
                success=sft.rate(counts["valid"],len(rows)),original_fraction=avg(legal,"original_fraction"),
                reversed_fraction=avg(legal,"reversed_fraction"),new_facts=avg(legal,"newly"),
                completion_mean=avg(rows,"completion_tokens"),reasoning_mean=avg(rows,"reasoning_tokens"))


def comparisons(rows,maps):
    group = {k:stats([r for r in rows if r["condition"]==k]) for k in maps}
    changes = {}
    for left,right in PAIRS:
        delta = {}
        for metric in ("success","reversal_scheduled","reversal_legal"):
            a,b = group[left][metric],group[right][metric]
            delta[metric]=None if a is None or b is None else b-a
        changes[f"{right} minus {left}"]=delta
    return dict(conditions=group,differences=changes,structures=len({r["structure"] for r in rows}))


def consistency(rows, permutation):
    result = {}
    for cond in sorted({r["condition"] for r in rows}):
        group = [r for r in rows if r["condition"]==cond]
        cases = {}
        for name in sorted({r["problem"] for r in group}):
            trials = [r for r in group if r["problem"]==name]
            legal = [r for r in trials if r.get("valid") is not None]
            cases[name] = dict(labels=[r["label"] for r in trials], legal=len(legal),
                               plans=Counter(digest(r["plan"]) for r in legal),
                               states=Counter(digest(r["final"]) for r in legal),
                               preferred=sum(tuple(map(tuple,r["plan"]))==rv.PREFERRED for r in legal))
        matched = []
        lookup = {(r["problem"].split("-")[-1],r["repetition"]):r for r in group}
        for a,b in (("123","413"),("123","99"),("123","376"),("99","376"),("178","310"),("123","70")):
            for n in range(1,4):
                x,y = lookup.get((a,n)),lookup.get((b,n))
                if not x or not y:
                    continue
                pair = dict(cases=[a,b],repetition=n,labels=[x["label"],y["label"]])
                if x.get("valid") is not None and y.get("valid") is not None:
                    pair.update(same_plan=x["plan"]==y["plan"],same_final=x["final"]==y["final"],
                                reversed_targets_met=[x["all_reversed"],y["all_reversed"]])
                    if b=="70":
                        renamed = [[k,*(permutation[z] for z in args)] for k,*args in x["plan"]]
                        pair["equivariant_plan"] = renamed==y["plan"]
                matched.append(pair)
        result[cond] = dict(cases=cases,matched=matched,across_goals=rv.repeats(group,"plan"),
                            across_starts=[g for g in rv.repeats(group,"plan",False) if not g["same_initial"]])
    return result


def report(dest,data,jobs,rows,mode):
    records = []
    for i,j in enumerate(jobs):
        base = dict(id=j["job_id"],condition=j["source"],problem=j["problem"],role=j["role"],
                    structure=j["structure"],repetition=j["repetition"])
        if i>=len(rows):
            records.append(dict(base,status="missing",label="missing"))
            continue
        row = rows[i]
        require(row["mode"]==mode and row["job_id"]==j["job_id"],"Wrong replay")
        p = sft.problem(j["problem"])
        pair = compare(row,p,data["maps"][j["source"]])
        result = pair[FORMAT]
        detail = rv.analyze(p,result["status"],result["canonical_plan"])
        records.append(dict(base,**detail,strict=pair[STRICT]["status"],operations=result["operations"],
                            raw=row["raw_answer"],completion_tokens=row["usage"]["completion_tokens"],
                            reasoning_tokens=row["usage"]["reasoning_tokens"]))
    lines = ["# 4108 ablations | "+("synthetic only" if mode=="mock" else "live"),"",
             "Discovery block includes the held-out-safe proxy 413 for 395. Only 123 is an exact replication.",
             "Discovery observations were selected after seeing errors. Repetitions share structures.",
             "Rates use scheduled jobs or legal completed plans. Missing, invalid and truncated responses are not reversals.",
             "Mean goal fractions and new reversed facts use legal plans only. Deltas are percentage points."]
    summary = {}
    for name,subset in (("Discovery block",[r for r in records if r["role"] in ("discovery","proxy for 395")]),
                        ("Additional cases",[r for r in records if r["role"] not in ("discovery","proxy for 395")]),
                        ("Combined exploratory",records)):
        comp = comparisons(subset,data["maps"])
        summary[name] = comp
        lines += ["",f"## {name} ({comp['structures']} distinct structures)","",
                  "|Condition|N|Missing|Legal|Valid|Illegal|Unmet|Complete|Partial|Other unmet|Trunc.|Format|Technical|Complete/N|Complete/legal|",
                  "|---|"+"---|"*14]
        for cond,a in comp["conditions"].items():
            c,l = a["counts"],a["labels"]
            fields = [cond,a["scheduled"],a["missing"],a["legal"],c["valid"],c["illegal_action"],c["unsatisfied_goal"],
                      l["complete_argument_reversal"],l["partial_argument_reversal"],l["other_unsatisfied_goal"],
                      c["truncated"],c["unparseable_output"],a["infrastructure"]]
            lines.append("|"+"|".join(map(str,fields))+"|"+"|".join(
                "NA" if n is None else f"{n:.1%}" for n in [a["reversal_scheduled"],a["reversal_legal"]])+"|")
        lines += ["","|Contrast|Success|Complete/N|Complete/legal|","|---|---|---|---|"]
        for pair,delta in comp["differences"].items():
            lines.append("|"+pair+"|"+"|".join("NA" if v is None else f"{100*v:+.1f}" for v in delta.values())+"|")
    summary["consistency"] = consistency(records,data["permutation"])
    lines += ["","## Case-level alignment","",
              "Columns follow repetition order. Preferred counts legal exact matches to the discovery sequence.",
              "The 70 case renames 123 with a→c, b→a, c→d, d→b. Compare its permuted action sequence separately.",
              "","|Case|Condition|Labels|Distinct legal plans|Distinct final states|Preferred|","|---|---|---|---|---|---|"]
    for cond,detail in summary["consistency"].items():
        for name,c in detail["cases"].items():
            lines.append(f"|{name}|{cond}|{', '.join(c['labels'])}|{len(c['plans'])}|{len(c['states'])}|{c['preferred']}|")
    dest.mkdir(parents=True,exist_ok=True)
    sft.write_lines(dest/"observations.jsonl",records)
    (dest/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    (dest/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
