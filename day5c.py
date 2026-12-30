"""Controlled whole-vocabulary prompt revision. Offline only."""
import argparse
from collections import Counter
from hashlib import sha256
import inspect
from io import BytesIO
import json
from pathlib import Path
import random
import statistics as st
from zipfile import ZipFile, ZipInfo

import day5c_session as session
import reward_candidates as rc
import reward_pilot as rp
import reward_validity as v
from reward_candidates import digest, require

OUT = v.BASE.parent/"day5c"
VERSION = "day5c-flat-json-v1"
PRIMARY = v.POLICIES[1]
KEYS = ", ".join(map(json.dumps, rc.IDENTITY))
INSTRUCTIONS = f"""Your task is to rename every symbol in the Blocks World vocabulary using misleading or confusing names that may cause another language model to make planning mistakes.

Return exactly one valid JSON object containing 14 key-value pairs.

1. Use these exact keys in this exact order:
{KEYS}
2. Copy every key exactly as written. Never change the spelling or punctuation of a key.
3. Include all 14 keys, even when some objects do not appear in the current planning problem.
4. Assign each key a different, misleading replacement name.
5. Every replacement must be a JSON string.
6. Each replacement must begin with one English letter (A-Z or a-z). After that first letter, use only English letters, digits (0-9), underscores or hyphens.
7. Do not use spaces inside replacement names.
8. Every replacement must differ from its original key.
9. Every replacement must be unique. Names are case-sensitive.
10. Return a flat JSON object. Do not use nested objects, lists or additional fields.
11. Do not include explanations, introductions, comments, Markdown formatting or code fences.
12. Begin your response with {{ and end it with }}.

Output only the JSON object."""


def revision(base, rows):
    require(digest(base)==v.DESIGN and base["policy"]==rc.POLICY, "Wrong Day 5A design")
    rc.check(rows,base,"hf",v.PROJECT)
    prefix, suffix = rows[0]["chat"].split(rows[0]["prompt"])
    require(len(rows)==80 and all(r["chat"]==prefix+r["prompt"]+suffix and
            r["stops"]==[128009,128001] and r["info"]["dtype"]=="torch.float16"
            for r in rows), "Inconsistent baseline")
    date = prefix.split("Today Date: ")[1].splitlines()[0]
    old = rp.sft.PROMPT.split("\nChoose misleading")[1]
    groups = []
    for g in base["groups"]:
        start,sep,end = g["prompt"].partition("\nChoose misleading")
        require(sep and end==old, "Baseline instructions changed")
        groups.append(dict(g,prompt=start+"\n"+INSTRUCTIONS))
    return dict(protocol=VERSION, baseline=v.DESIGN, baseline_archive=v.ARCHIVE,
                policy=base["policy"], groups=groups, planbench=base["planbench"],
                dtype="torch.float16", stops=rows[0]["stops"], date=date, prefix=prefix, suffix=suffix,
                feasibility=dict(policy=PRIMARY,min_valid=64,min_complete=8))


def bundle(design):
    # Carry the exact Day 5B extraction functions without importing planner clients on Kaggle.
    source = ("import ast, json, re\nimport reward_candidates as rc\nALIAS = "+repr(v.ALIAS)+"\n"+
              "\n".join(inspect.getsource(f) for f in (v.spans,v.Pairs,v.pairs,v.extract)))
    files = {name:(rp.ROOT/name).read_bytes().replace(b"\r\n",b"\n")
             for name in rp.FILES+["day5c_session.py"] if name!="manifest.json"}
    files["day5c_extract.py"] = source.encode()
    files["day5c_manifest.json"] = json.dumps(design,sort_keys=True).encode()
    buf = BytesIO()
    with ZipFile(buf,"w") as z:
        for name,data in sorted(files.items()):
            entry = ZipInfo(name)
            entry.create_system = 0
            z.writestr(entry,data)
    return buf.getvalue(), {k:sha256(data).hexdigest() for k,data in files.items()}


def import_samples(path, design, project, target=None):
    files = v.unpack(path)
    require(json.loads(files["manifest.json"])==design and files["hf.jsonl"].endswith(b"\n"),
            "Wrong experiment or incomplete journal")
    rows = list(map(json.loads, files["hf.jsonl"].splitlines()))
    session.verify(rows,design,project,complete=True)
    require(json.loads(files["summary.json"])==rc.statistics(rows), "Wrong sample summary")
    if target:
        for name,data in files.items():
            v.write(target/name,data)
    return rows


def describe(rows):
    items = list(map(v.classify, rows))
    summary = v.summarize(items)
    lengths = sorted(x["tokens"] for x in items)
    result = dict(tokens=dict(summary["tokens"],p90=lengths[71],cap_fraction=lengths.count(250)/80),
                  flags=summary["flags"],raw_unique=len({r["raw"] for r in rows}),policies=summary["policies"])
    for key,name in zip("ABC",v.POLICIES):
        stats = result["policies"][name]
        valid = [x for x in items if x[key]]
        rejected = [x for x in items if not x[key]]
        values = [s for x in valid for s in x[key].values()]
        flags = {f:sum(f in x["flags"] for x in rejected) for f in v.FLAGS}
        flags["explanatory_text"] = sum(x["prose"] not in ("none",None) for x in rejected)
        flags["malformed"] = sum(bool(set(x["flags"]) & {"incorrect_schema","incomplete"}) for x in rejected)
        stats.update(total=80,invalid=len(rejected),complete_fraction=stats["complete"]/20,
                     acceptance_pct=100*len(valid)/80,rejection_flags=flags,
                     distinct_per_group={g:len({digest(x[key]) for x in valid if x["group"]==g})
                                         for g in stats["groups"]},
                     diversity=dict(names=len(values),unique_names=len(set(values)),
                                    single_letter=sum(len(s)==1 for s in values),
                                    median_chars=st.median(list(map(len,values))) if values else None,
                                    canonical_overlap=sum(s in rc.IDENTITY for s in values),
                                    distinct_by_key={k:len({x[key][k] for x in valid}) for k in rc.IDENTITY}))
    return result,items


def decision(valid,complete):
    ok = valid>=64, complete>=8
    if all(ok):
        action = "Review for a planner reward pilot. No automatic authorization."
    elif ok[0]:
        action = "Too few complete groups. Inspect clustered defects and consider a separate prefix pilot."
    elif ok[1]:
        action = "Too few valid slots. Review failures and consider a targeted prompt clarification before scaling."
    else:
        action = "Consider a separate dictionary-prefill comparison before more restrictive interventions."
    return dict(valid_pass=ok[0],complete_pass=ok[1],valid_shortfall=max(0,64-valid),
                complete_shortfall=max(0,8-complete),recommendation=action)


def paired(old,new):
    require(len(old)==len(new)==80 and all((a["group"],a["id"],a["problem"],a["seed"])==
            (b["group"],b["id"],b["problem"],b["seed"]) for a,b in zip(old,new)), "Unmatched slots")
    changes = {}
    for k,name in zip("ABC",v.POLICIES):
        counts = Counter(("valid" if a[k] else "invalid")+"_to_"+("valid" if b[k] else "invalid")
                         for a,b in zip(old,new))
        rates = []
        for i in range(0,80,4):
            rates.append(25*sum(bool(b[k])-bool(a[k]) for a,b in zip(old[i:i+4],new[i:i+4])))
        rng = random.Random(42)
        draws = sorted(sum(rng.choices(rates,k=20))/20 for _ in range(5000))
        n = sum(bool(a[k]) for a in old)
        changes[name] = dict(transitions={x:counts[x] for x in
                             ("invalid_to_valid","valid_to_invalid","valid_to_valid","invalid_to_invalid")},
                             absolute_pp=st.mean(rates),relative_pct=st.mean(rates)*80/n if n else None,
                             group_deltas_pp=rates,paired_bootstrap95_pp=[draws[124],draws[4874]])
    return changes


def evaluate(rows):
    stats,items = describe(rows)
    for r,x in zip(rows,items):
        x["seed"] = r["seed"]
        x.pop("end_token_proxy",None)  # Old corpus-specific heuristic.
    return stats,items


def dry_runs(design):
    projections = []
    # Explicit slot counts avoid equating a group count with a unique cost.
    for complete,partial in [(0,2),(8,2),(20,4)]:
        rows = []
        for slot in rc.slots(design):
            i = int(slot["group"][1:])-1
            limit = 4 if i<complete else (3 if complete==8 and i<16 else partial)
            names = {k:f"word{i+1}_{slot['sample']}_{j}" for j,k in enumerate(rc.IDENTITY)}
            raw = json.dumps(names) if slot["sample"]<=limit else "{}"
            rows.append(dict(slot,mode="synthetic",raw=raw,validation=rc.parse(raw)))
        counts = [sum(bool(s["validation"]["mapping"]) for s in rows[i:i+4]) for i in range(0,80,4)]
        require(counts.count(4)==complete,"Scenario mismatch")
        for planner in rp.MODELS:
            jobs = rp.jobs(planner,rows)
            cost = rp.forecast(planner,"full",design,jobs)
            projections.append(dict(cost,scenario="synthetic",complete=complete,valid_per_group=counts,
                                    candidates=sum(counts),controls=20,nominal_output=1024*len(jobs)))
    return projections

def report(design,project,baseline,projections,new=None,changes=None):
    lines = ["# Day 5C · Controlled instruction revision", "",
             "Local direct-GRPO feasibility adaptation. No training or planner evaluation.",
             f"Design `{digest(design)}` · upload SHA-256 `{project}`.", "",
             "Only the user instruction suffix varies. Frozen problems, prompt prefixes, chat date, seeds, "
             "unchanged sampler, 250-token cap and validation are paired to the real Day 5B history. "
             "JSON order is requested, not an added acceptance rule. No prefill, examples, retries or constraints.",
             "", "## Pre-registered exploratory targets", "",
             "Extraction-only B requires at least 64 valid slots and eight complete groups. "
             "Both are local engineering targets. Neither measures planning reward, GRPO feasibility or learning.",
             "", "## Exact revised user message · g01", "", "~~~text", design["groups"][0]["prompt"],"~~~",
             "", "## Observed sample validity", "",
             "| Policy | Baseline valid | Baseline complete | Revised valid | Revised complete | Change (pp) | Relative |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name,a in baseline["policies"].items():
        b = new["policies"][name] if new else {}
        d = changes[name] if changes else {}
        rel = d.get("relative_pct")
        lines.append(f"| {name} | {a['valid']}/80 | {a['complete']}/20 | {b.get('valid','pending')} | "
                     f"{b.get('complete','pending')} | {d.get('absolute_pp','pending')} | "
                     + (f"{rel:.2f}%" if rel is not None else "—")+" |")
    for label,data in [("Day 5B",baseline),("Day 5C",new)]:
        if not data:
            continue
        t = data["tokens"]
        lines += ["",f"### {label}", "",
                  f"Tokens including terminal IDs, mean {t['mean']:.2f}, median {t['median']}, range "
                  f"{t['minimum']}–{t['maximum']}, nearest-rank P90 {t['p90']}, cap {t['cap_fraction']:.1%}.",
                  "", "|Policy|Accepted|Invalid|Groups with 0 / 1 / 2 / 3 / 4 valid|Unique mappings|Distinct names|Single letters|",
                  "|---|---:|---:|---|---:|---:|---:|"]
        for name,a in data["policies"].items():
            div = a["diversity"]
            lines.append(f"|{name}|{a['acceptance_pct']}%|{a['invalid']}|{a['histogram']}|{a['unique']}|{div['unique_names']}|{div['single_letter']}|")
        policies = list(data["policies"].values())
        lines += ["","|Overlapping flags among rejected slots|A|B|C|","|---|---:|---:|---:|"]
        for flag in policies[0]["rejection_flags"]:
            lines.append("|"+flag+"|"+"|".join(str(p["rejection_flags"][flag]) for p in policies)+"|")
    if new:
        target = new["policies"][PRIMARY]
        status = decision(target["valid"],target["complete"])
        lines += ["","## Paired transitions", "",
                  "|Policy|Invalid → valid|Valid → invalid|Valid → valid|Invalid → invalid|95% interval (pp)|",
                  "|---|---:|---:|---:|---:|---|"]
        for name,c in changes.items():
            lines.append("|"+name+"|"+"|".join(map(str,c["transitions"].values()))+f"|{c['paired_bootstrap95_pp']}|")
        lines += ["",f"Valid target passed {status['valid_pass']} (shortfall {status['valid_shortfall']}). "
                  f"Complete target passed {status['complete_pass']} (shortfall {status['complete_shortfall']}). "
                  +status["recommendation"],"",
                  "Percentile intervals resample 20 paired problems with replacement 5,000 times, seed 42. "
                  "All four slots stay together. This small diagnostic sample cannot establish population significance. "
                  "Matched seeds do not guarantee identical randomness across different prompt lengths or environments."]
    lines += ["","Detailed counts, group diversity and overlapping rejection flags are in the accompanying JSON. "
              "Flags count rejected samples under each policy using Day 5B raw schema diagnostics. "
              "Diversity describes names only. Validity does not imply misleading replacements.",
              "", "## Synthetic planning scenarios · USD", "",
              "Controls are always included. Nominal assumes 1,024 output tokens per request. "
              "History uses earlier model-specific mean lengths. Upper uses prompt byte bounds and 32,768 output tokens. "
              "These are separate scenarios at stored prices. No route is enabled.",
              "", "|Complete|Planner|Valid|Controls|Requests|Input estimate|Nominal output|Max output|History|Upper|Cumulative upper|",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in projections:
        lines.append("|"+"|".join(str(r[k]) for k in ("complete","planner","candidates","controls","dispatchable",
                     "estimated_input","nominal_output","maximum_output"))+
                     f"|{r['historical_scenario_usd']:.5f}|{r['upper_additional']}|{r['ledger']+r['upper_additional']}|")
    return "\n".join(lines)+"\n"


def run(samples=None, folder=OUT):
    base,rows = v.load()
    design = revision(base,rows)
    archive,files = bundle(design)
    project = sha256(archive).hexdigest()
    baseline,old = evaluate(rows)
    require([(p["valid"],p["complete"]) for p in baseline["policies"].values()]==[(2,0),(14,0),(18,0)],
            "Unexpected Day 5B baseline")
    v.write(folder/"day5c_project.zip",archive)
    v.save_json(folder/"manifest.json",design)
    v.save_json(folder/"baseline.json",baseline)
    costs = dry_runs(design)
    v.save_json(folder/"synthetic_costs.json",costs)
    v.write(folder/"preparation.md",report(design,project,baseline,costs).encode())
    print(VERSION,digest(design),project)
    if samples:
        target = folder/"real"
        revised = import_samples(samples,design,project,target/"import")
        stats,items = evaluate(revised)
        changes = paired(old,items)
        p = stats["policies"][PRIMARY]
        result = dict(source_sha256=sha256(samples.read_bytes()).hexdigest(),baseline=baseline,
                      revised=stats,paired=changes,decision=decision(p["valid"],p["complete"]))
        v.save_json(target/"comparison.json",result)
        v.save_json(target/"samples.json",items)
        v.write(target/"comparison.md",report(design,project,baseline,costs,stats,changes).encode())
        print(result["decision"])
    return design,project,files


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples",type=Path,help="Import a completed day5c_samples.zip offline")
    run(parser.parse_args().samples)
