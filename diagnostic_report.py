"""Matched diagnostics only. No SFT eligibility decisions or exports."""
from collections import Counter, defaultdict
from decimal import Decimal as D
from itertools import combinations
import json
from statistics import mean, median

from base_swapper import require
from blocksworld import describe, execute, IllegalAction
from extraction import compare, FORMAT, STRICT
import sft

TYPES = ("valid","incorrect","truncated","other","missing")
SOURCES = ("original","R-Sw","B-Sw")


def audit_plan(p, result):
    state = p.initial
    trajectory = [describe(state)]
    for i,action in enumerate(result["canonical_plan"],1):
        try:
            state = execute(p,state,tuple(action))
        except IllegalAction as exc:
            require(result["status"]=="illegal_action" and result["index"]==i and
                    result["reason"]==str(exc) and result["states"]==trajectory,"Illegal action mismatch")
            return dict(index=i,action=action,reason=str(exc))
        trajectory.append(describe(state))
    missing = p.goal-state
    require(result["status"]==("unsatisfied_goal" if missing else "valid") and
            trajectory==result["states"],"Goal or trajectory mismatch")
    return dict(unmet=describe(missing)) if missing else None


def kind(status):
    if status in sft.FAIL:
        return "incorrect"
    return status if status in TYPES else "other"


def matrix(left,right):
    require(left.keys()==right.keys(),"Unmatched assignments")
    table = {x:dict.fromkeys(TYPES,0) for x in TYPES}
    raw = Counter()
    for p,a in left.items():
        b = right[p]
        table[kind(a)][kind(b)] += 1
        raw[f"{a} -> {b}"] += 1
    complete = sum(a!="missing" and right[p]!="missing" for p,a in left.items())
    substantive = sum(a not in sft.ERROR|{"missing"} and right[p] not in sft.ERROR|{"missing"}
                      for p,a in left.items())
    return dict(scheduled=len(left),matched=complete,missing=len(left)-complete,
                substantive=substantive,excluded_errors=complete-substantive,table=table,exact=raw)


def summarize(rows):
    recorded = [x for x in rows if x["status"]!="missing"]
    stats = sft.score([x["status"] for x in recorded],len(rows))
    stats.pop("decision")
    stats.update(completed=len(recorded),valid_rate=stats["counts"]["valid"]/len(rows),
                 truncated_rate=stats["counts"]["truncated"]/len(rows),
                 ledger_usd=sum((D(r["ledger_usd"]) for r in recorded),D(0)),
                 reported_usd=sum((D(r["reported_usd"]) for r in recorded if r["reported_usd"] is not None),D(0)))
    for key in ("completion_tokens","reasoning_tokens","latency_s"):
        values = [r[key] for r in recorded if r[key] is not None]
        stats[key] = dict(n=len(values),mean=mean(values) if values else None,median=median(values) if values else None)
    return stats


def analyze(records, selected, policy):
    cells = defaultdict(dict)
    breakdown = defaultdict(Counter)
    for r in records:
        status = r[policy]["status"]
        p = r["problem"]
        for label in (["A","B"] if p in selected else ["A"]):
            if label=="A" and r["cap"]!=8192:
                continue
            key = f"{label} {r['cap']} {r['source']}"
            require(p not in cells[key],"Duplicate matched cell")
            cells[key][p] = dict(r,status=status)
            for feature in ("blocks","optimal","collision"):
                breakdown[f"{key} {feature}={r[feature]}"][status] += 1
    def statuses(key):
        return {p:v["status"] for p,v in cells[key].items()}
    pairs = {}
    for prefix in ("A 8192","B 8192","B 16384"):
        for a,b in combinations(SOURCES,2):
            pairs[f"{prefix} {a} vs {b}"] = matrix(statuses(prefix+" "+a),statuses(prefix+" "+b))
    for source in SOURCES:
        pairs["B 8192 vs 16384 "+source] = matrix(statuses("B 8192 "+source),statuses("B 16384 "+source))
    return dict(groups={k:summarize(list(v.values())) for k,v in cells.items()},pairs=pairs,breakdown=breakdown)


def report(folder,mode,ids,data,parents,groups):
    selected = {r["problem"] for r in data["selection"]["selected"]}
    records = []
    for name,jobs,rows in [("parent",data["pilot"],parents),
                           *((k,data["batches"][k],v) for k,v in groups.items())]:
        for i,j in enumerate(jobs):
            r = rows[i] if i<len(rows) else None
            cid = j["candidate_id"]
            entry = {k:j[k] for k in ("job_id","problem","blocks","optimal","source","candidate_id")}
            entry.update(cap=j["request"]["max_tokens"],collision=data["flags"].get(cid,{}).get("case_collision"),
                         origin=name,selected=j["problem"] in selected)
            if r is None:
                entry.update({policy:dict(status="missing") for policy in (STRICT,FORMAT)})
            else:
                require(r["mode"]==mode and r["job_id"]==j["job_id"] and r["request"]==j["request"],"Wrong record")
                p = sft.problem(j["problem"])
                both = compare(r,p,data["mappings"][cid])
                for result in both.values():
                    if result["canonical_plan"] is not None:
                        result["independent_check"] = audit_plan(p,result)
                entry.update(both,raw_answer=r["raw_answer"],run_id=r["run_id"],attempt=r["attempt"],
                             ledger_usd=r["ledger_usd"],reported_usd=r.get("reported_usd"),
                             latency_s=r["latency_s"],completion_tokens=r["usage"]["completion_tokens"],
                             reasoning_tokens=r["usage"]["reasoning_tokens"])
            records.append(entry)
    policies = {p:analyze(records,selected,p) for p in (FORMAT,STRICT)}
    costs = {k:sum((D(r["ledger_usd"]) for r in v),D(0)) for k,v in groups.items()}
    title = "SYNTHETIC fixtures only" if mode=="mock" else "Recorded results and outstanding assignments"
    lines = [f"# Day 4D | {title}", "", f"Runs {ids}. New ledger USD {sum(costs.values())}.",
             "A covers 50 problems. B reuses ten of those problems and their low-cap observations.",
             "Each B comparison is a fresh stochastic draw. The cap alone cannot explain changes.",
             "Repeated vocabularies and matched conditions are dependent. This exploratory sample cannot represent all PlanBench.",
             "Truncation leaves correctness unknown. Confirmed rates divide by scheduled jobs. Conditional rates use evaluable plans.",
             "Other includes formatting, refusal, empty and technical outcomes. Exact categories are in summary.json.",
             "Ledger amounts overlap across analyses. Only new journal entries count toward additional expenditure.",
             "See observations.jsonl for problem IDs, both policies, raw answers and independent action replay."]
    for policy,summary in policies.items():
        lines += ["",f"## {policy}","","|Group|Done/assigned|Valid|Illegal|Goal missed|Trunc.|Format|Technical|Confirmed|Conditional|Non-success|USD|",
                  "|---|"+"---|"*11]
        for key,a in sorted(summary["groups"].items()):
            c = a["counts"]
            rates = ["NA" if x is None else f"{x:.1%}" for x in (a["lower"],a["conditional"],a["non_success"])]
            lines.append(f"|{key}|{a['completed']}/{a['scheduled']}|{c['valid']}|{c['illegal_action']}|{c['unsatisfied_goal']}|"
                         f"{c['truncated']}|{c['unparseable_output']}|{a['infrastructure_or_invalid']}|"+"|".join(rates)+f"|{a['ledger_usd']}|")
        lines += ["","Mean / median for recorded values","","|Group|Completion|Reasoning|Latency (s)|","|---|---|---|---|"]
        for key,a in sorted(summary["groups"].items()):
            fields = [a[f] for f in ("completion_tokens","reasoning_tokens","latency_s")]
            lines.append(f"|{key}|"+"|".join(f"{f['mean']:.1f} / {f['median']:.1f}" if f["n"] else "NA" for f in fields)+"|")
        for key,m in summary["pairs"].items():
            lines += ["",f"### {key}",f"Matched {m['matched']}/{m['scheduled']}, missing {m['missing']}, technical exclusions {m['excluded_errors']}.",
                      "", "|First / second|"+"|".join(TYPES)+"|","|---|"+"---|"*5]
            lines += [f"|{k}|"+"|".join(map(str,v.values()))+"|" for k,v in m["table"].items()]
    lines += ["","## Confirmed errors under format-v1",""]
    failures = [r for r in records if r[FORMAT]["status"] in sft.FAIL]
    if not failures:
        lines.append("None among recorded answers.")
    for r in failures:
        lines.append(f"- {r['problem']} {r['candidate_id']} {r['cap']} — {r[FORMAT]['independent_check']}")
    folder.mkdir(parents=True,exist_ok=True)
    summary = dict(mode=mode,ids=ids,additional_ledger=costs,policies=policies)
    outputs = {"observations.jsonl":"".join(json.dumps(r,default=str)+"\n" for r in records),
               "summary.json":json.dumps(summary,indent=2,default=str)+"\n",
               "report.md":"\n".join(lines)+"\n"}
    for filename,text in outputs.items():
        path = folder/filename
        if path.exists():
            require(path.read_text(encoding="utf-8")==text,f"Prior report differs in {path}")
        else:
            with path.open("x",encoding="utf-8") as f:
                f.write(text)
