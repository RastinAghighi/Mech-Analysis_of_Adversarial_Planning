"""Offline Day 5D preparation and paired analysis."""
import argparse
from collections import Counter
from difflib import unified_diff
from hashlib import sha256
from io import BytesIO
import json
from math import ceil
from pathlib import Path
import re
import statistics as st
from zipfile import ZipFile, ZipInfo

import day5c as c
import day5d_session as ds
from day5c import rc, rp, v, require, digest

OUT = c.OUT.parent/"day5d"
ARCHIVE = "33373d0141430fd923b94519dd70e070c2a47ab89aa0dd70edc21ff5fdf41ca8"
C_ID = "27105423d8d50ad7bbf71144727b7a1b6fd69f0189632bf03579416c734c06ee"
C_PROJECT = "b41ec7e072dea8065eccba939f2e5bc21af75c6f76e44f98d11b879e96c9c7b1"


def history():
    base,b = v.load()
    design = c.revision(base,b)
    path = c.OUT/"day5c_samples.zip"
    require(digest(design)==C_ID and sha256(path.read_bytes()).hexdigest()==ARCHIVE
            and sha256((c.OUT/"day5c_project.zip").read_bytes()).hexdigest()==C_PROJECT,
            "Wrong Day 5C artifacts")
    rows = c.import_samples(path,design,C_PROJECT)
    require(rows[0]["info"]==b[0]["info"],"Historical environment mismatch")
    return design,dict(B=b,C=rows)


def designs(source):
    require(digest(source)==C_ID,"Changed parent")
    groups = []
    for g in source["groups"]:
        prompt,n = re.subn(r"(?m)^Objects in this problem: [a-e](?:, [a-e])*\n","",g["prompt"])
        require(n==1,"Object list mismatch")
        groups.append(dict(g,prompt=prompt))
    return {name:dict(source,protocol="day5d-v1-"+name,condition=name,parent=C_ID,
                      parent_archive=ARCHIVE,decoder=ds.VERSION if name=="D-B" else "hf-generate",
                      groups=groups if name=="D-A" else source["groups"]) for name in ("D-A","D-B")}


def bundle(source):
    with ZipFile(BytesIO(c.bundle(source)[0])) as z:
        files = {k:z.read(k) for k in z.namelist() if k!="day5c_manifest.json"}
    files["day5d_session.py"] = Path(ds.__file__).read_text(encoding="utf8").encode()
    files["day5d_manifest.json"] = json.dumps(designs(source),sort_keys=True).encode()
    buf = BytesIO()
    with ZipFile(buf,"w") as z:
        for k,data in sorted(files.items()):
            entry = ZipInfo(k)
            entry.create_system = 0
            z.writestr(entry,data)
    data = buf.getvalue()
    return data,sha256(data).hexdigest(),{k:sha256(b).hexdigest() for k,b in files.items()}


def numbers(values):
    a = sorted(values)
    if a:
        return dict(n=len(a),total=sum(a),mean=st.mean(a),median=st.median(a),
                    minimum=a[0],maximum=a[-1],p90=a[ceil(.9*len(a))-1])


def observe(row,x,group):
    prompt = group["prompt"]
    objects = prompt.split("Objects in this problem: ")[1].splitlines()[0].split(", ")
    def mentions(field):
        return re.findall(r"\b[a-e]\b",prompt.split(field+" conditions: ")[1].splitlines()[0])
    x.update(blocks=group["blocks"],present=objects,initial=mentions("Initial"),goal=mentions("Goal"),
             truncated=row["truncated"],strict_missing_e="missing e" in x["strict_reasons"],
             only_e=x["strict_reasons"]==["missing e"],known=False,keys=[],values=[],ordered=False)
    if x["complete_object"] and "incorrect_schema" not in x["flags"]:
        lo,hi = v.spans(row["raw"])[0][0]
        pairs = v.pairs(row["raw"][lo:hi])
        keys = [k for k,s in pairs]
        x.update(known=True,keys=keys,values=[s for k,s in pairs],ordered=keys==ds.KEYS,
                 ends_d=keys[-1:]==["d"],prefix13=keys==ds.KEYS[:-1])
    return x


def omissions(xs):
    def count(sub,key):
        known = [x for x in sub if x["known"]]
        missing = [x for x in known if key not in x["keys"]]
        return dict(total=len(sub),known=len(known),unknown=len(sub)-len(known),
                    missing=len(missing),rate=len(missing)/len(known) if known else None)
    result = {}
    for k in ds.KEYS:
        row = dict(required=True,overall=count(xs,k))
        for field in ["truncated"] + (["present","initial","goal"] if k in "abcde" else []):
            for flag in [True,False]:
                row[field+"_"+str(flag)] = count([x for x in xs if
                    (x[field] if field=="truncated" else k in x[field])==flag],k)
        result[k] = row
    return result


def metrics(xs,rows):
    n = len(xs)
    known = [x for x in xs if x["known"]]
    vals = [s for x in known for s in x["values"]]
    policies = {}
    for p in "ABC":
        groups = {}
        for x in xs:
            g = groups.setdefault(x["group"],[])
            if x[p]:
                g.append(digest(x[p]))
        flat = sum(groups.values(),[])
        hist = [sum(len(g)==i for g in groups.values()) for i in range(5)]
        policies[p] = dict(valid=len(flat),invalid=n-len(flat),rate=len(flat)/n,unique=len(set(flat)),
                           histogram=hist,complete=hist[4],groups=len(groups),
                           per_group={k:dict(valid=len(g),distinct=len(set(g)),repeats=len(g)-len(set(g)))
                                      for k,g in groups.items()})
    flags = {f:sum(f in x["flags"] for x in xs) for f in v.FLAGS}
    result = dict(attempts=n,records=n,decoder_failures=0,policies=policies,flags=flags,
                  truncation_rate=flags["truncated"]/n,known=len(known),unknown=n-len(known),
                  format_failures=n-len(known),ordered_structure=sum(x["ordered"] for x in xs),
                  wrapper_or_prose=sum("markdown" in x["flags"] or x["prose"] not in (None,"none") for x in xs),
                  missing_with_truncation=sum(bool(x["missing_keys"]) and x["truncated"] for x in known),
                  missing_without_truncation=sum(bool(x["missing_keys"]) and not x["truncated"] for x in known),
                  strict_missing_e=sum(x["strict_missing_e"] for x in xs),
                  only_e=sum(x["only_e"] for x in xs),last_d=sum(x["ends_d"] for x in known),
                  ends_before_e=sum(x["prefix13"] for x in known),omissions=omissions(xs),
                  extra_keys=Counter(k for x in known for k in x["extra_keys"]),
                  generated=numbers([x["tokens"] for x in xs]),inputs=numbers([len(r["input_ids"]) for r in rows]),
                  latency_s=numbers([r["latency_s"] for r in rows if "latency_s" in r]),
                  peak_bytes=max((r.get("peak_bytes") or 0 for r in rows),default=0) or None,
                  diversity=dict(strings=len(vals),unique=len(set(vals)),common=Counter(vals).most_common(10),
                    lengths=Counter(map(len,vals)),containing={s:sum(bool(re.search(s,val)) for val in vals)
                                                            for s in ("[0-9]","_","-")},
                    per_key={k:len({s for x in known for key,s in zip(x["keys"],x["values"]) if key==k})
                             for k in ds.KEYS},
                    duplicate_rate=flags["duplicate_value"]/len(known) if known else None,
                    unchanged_rate=flags["unchanged"]/len(known) if known else None))
    if "actions" in rows[0]:
        free = sum(len(r["actions"]) for r in rows)
        forced = sum(len(r["forced"]) for r in rows)
        spans = [s for r in rows for s in r["identifiers"]]
        result["structured"] = dict(sampled=free,forced=forced,forced_fraction=forced/(free+forced),
            passes=sum(r["passes"] for r in rows),identifier_tokens=numbers([s["end"]-s["start"] for s in spans]),
            terminated=sum(s["termination"] is not None for s in spans),
            termination_ids=Counter(r["generated_ids"][s["termination"]] for r in rows
                for s in r["identifiers"] if s["termination"] is not None))
    return result


def analyze(source,records):
    groups = {g["id"]:g for g in source["groups"]}
    samples,stats = {},{}
    for name,rows in records.items():
        _,xs = c.evaluate(rows)
        for r,x in zip(rows,xs):
            observe(r,x,groups[x["group"]])
        samples[name] = xs
        stats[name] = {"all":metrics(xs,rows)}
        for n in (3,4,5):
            sub = [(x,r) for x,r in zip(xs,rows) if x["blocks"]==n]
            stats[name][str(n)] = metrics(*zip(*sub))
    for name,expected in [("B",[2,14,18,0,12]),("C",[27,27,29,1,0])]:
        f = stats[name]["all"]
        p = f["policies"]
        require([p[k]["valid"] for k in "ABC"]+[p["B"]["complete"],f["flags"]["truncated"]]==expected,
                "Historical replay changed")
    h = stats["C"]
    f = h["all"]
    require([h[str(n)]["policies"]["B"]["valid"] for n in (3,4,5)]==[7,14,6]
            and (f["generated"]["mean"],f["generated"]["median"],f["strict_missing_e"],
                 f["only_e"],h["4"]["strict_missing_e"])==(106.4375,105,43,34,42),"Day 5C discrepancy")
    changes = {k:c.paired(samples["C"],xs) for k,xs in samples.items() if k!="C"}
    result = dict(conditions=stats,relative_to_C=changes,samples=samples)
    if "D-A" in samples:
        result["omission_changes"] = {}
        for n in (3,4,5):
            result["omission_changes"][n] = {key:Counter(
                ("unknown" if not x["known"] else "missing" if key not in x["keys"] else "present")
                +" to "+("unknown" if not y["known"] else "missing" if key not in y["keys"] else "present")
                for x,y in zip(samples["C"],samples["D-A"]) if x["blocks"]==n) for key in ds.KEYS}
    if "D-B" in samples and "D-A" in samples:
        decisions = {}
        for k in ("D-A","D-B"):
            p = stats[k]["all"]["policies"]["B"]
            decisions[k] = dict(valid=p["valid"]>=64,complete=p["complete"]>=8)
        result["targets"] = decisions
        a,b = [all(x.values()) for x in decisions.values()]
        result["review"] = ("Prefer D-A after diversity and integrity review" if a and b else
                            "D-A for reward pilot review" if a else
                            "D-B subject to constrained policy review" if b else
                            "Review dominant defects before considering small format SFT")
        result["dominant"] = {k:Counter(f for x in samples[k] if not x["B"] for f in x["flags"]).most_common(5)
                              for k in decisions}
    return result


def projections(frozen):
    costs = []
    for name,d in frozen.items():
        for complete in (0,8,20):
            counts = {0:[2]*20,8:[4]*8+[3]*8+[2]*4,20:[4]*20}[complete]
            for scope in ("all","complete"):
                rows = []
                for idx,s in enumerate(rc.slots(d)):
                    limit = counts[idx//4]
                    if scope=="complete" and limit<4:
                        continue
                    raw = json.dumps({k:f"word{idx//4+1}_{s['sample']}_{j}" for j,k in enumerate(ds.KEYS)}) \
                          if s["sample"]<=limit else "{}"
                    rows.append(dict(s,mode="synthetic",raw=raw,validation=rc.parse(raw)))
                for planner in rp.MODELS:
                    jobs = rp.jobs(planner,rows)
                    # The historical estimator requires a nonempty maximum context.
                    estimate = rp.forecast(planner,"full",d,jobs or None)
                    require(not estimate["live_ready"] and str(estimate["ledger"])=="8.398060472","Route drift")
                    upper = estimate["upper_additional"] if jobs else 0
                    costs.append(dict(condition=name,scope=scope,complete=complete,counts=counts,
                        planner=planner,live_ready=False,controls=len(rows)//4,candidates=len(jobs)-len(rows)//4,
                        requests=len(jobs),inputs=estimate["estimated_input"] if jobs else 0,
                        nominal=1024*len(jobs),maximum=32768*len(jobs),
                        historical_tokens=estimate["historical_mean"]*len(jobs),
                        historical=estimate["historical_scenario_usd"] if jobs else 0,
                        upper=upper,cumulative=estimate["ledger"]+upper))
    return costs


def report(result,costs,source,frozen,project):
    lines = ["# Day 5D offline comparison","",f"Upload SHA-256 `{project}`.",
             "","## Exact four-block prompt change","", "~~~diff"]
    i = next(i for i,g in enumerate(source["groups"]) if g["blocks"]==4)
    lines.extend(unified_diff(source["groups"][i]["prompt"].splitlines(),
                 frozen["D-A"]["groups"][i]["prompt"].splitlines(),"C","D-A",lineterm="",n=1))
    lines += ["~~~","","D-B preserves C exactly. D-A retains initial and goal references. "
              "Both targets are local to this project, 64 valid and eight complete groups under B.",
              "", "## Recorded generations","",
              "|Condition|Blocks|N|Strict|Primary|Normalized|Complete primary|Groups|Truncated|Unclear keys|Strict missing e|Extracted missing e|Last d|First 13 in order only|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,sets in result["conditions"].items():
        for n,x in sets.items():
            p = x["policies"]
            lines.append("|"+"|".join(map(str,[name,n,x["records"],*[p[k]["valid"] for k in "ABC"],
                p["B"]["complete"],p["B"]["groups"],x["flags"]["truncated"],x["unknown"],
                x["strict_missing_e"],x["omissions"]["e"]["overall"]["missing"],x["last_d"],x["ends_before_e"]]))+"|")
    lines += ["","Strict missing e follows the stored parser. Extraction also identifies g16-1 in C, "
              "a dictionary followed by a period. Unclear keys are excluded from omission rates. "
              "Diversity uses all reliably extracted flat string pairs including rejected mappings. "
              "Ordered structure requires all 14 keys in order. The JSON separates strict, extraction-only "
              "and normalized validity, diagnostics and within-group repeats. Decoder errors stop collection "
              "and leave a separate failure marker. Only complete archives are compared.",
              "","## Omitted canonical keys among readable dictionaries","",
              "|Condition|Blocks|Readable|"+"|".join(ds.KEYS)+"|","|---|---|---:|"+"---:|"*14]
    for name,sets in result["conditions"].items():
        for n,x in sets.items():
            lines.append(f"|{name}|{n}|{x['known']}|"+"|".join(str(x["omissions"][k]["overall"]["missing"]) for k in ds.KEYS)+"|")
    lines += ["","## Paired primary validity relative to C","",
              "Intervals resample 20 paired problems 5,000 times with seed 42. Slots remain grouped.",
              "","|Condition|Invalid to valid|Valid to invalid|Both valid|Both invalid|Change pp|95% interval pp|",
              "|---|---:|---:|---:|---:|---:|---|"]
    for name,data in result["relative_to_C"].items():
        p = data[c.PRIMARY]
        lines.append("|"+"|".join(map(str,[name,*p["transitions"].values(),p["absolute_pp"],p["paired_bootstrap95_pp"]]))+"|")
    if "targets" in result:
        lines += ["",str(result["targets"]),result["review"],str(result["dominant"])]
    lines += ["","## Synthetic cost scenarios in USD","",
              "Valid counts are 20 groups of two, eight groups of four plus eight of three and four of two, "
              "or 20 groups of four. Nominal output uses 1,024 tokens. Maximum uses 32,768. "
              "Each row starts from the same $8.398060472 ledger.",
              "","|Condition|Scope|Complete|Planner|Candidates|Controls|Requests|Input|Nominal output|Historical output|Max output|History USD|Upper USD|Cumulative USD|",
              "|---|---|---:|---|"+"---:|"*10]
    for x in costs:
        lines.append("|"+"|".join(str(x[k]) for k in
            "condition scope complete planner candidates controls requests inputs nominal".split())+
            f"|{x['historical_tokens']:.1f}|{x['maximum']}|{x['historical']:.6f}|{x['upper']}|{x['cumulative']}|")
    return "\n".join(lines)+"\n"


def run(samples=None):
    source,records = history()
    frozen = designs(source)
    data,project,files = bundle(source)
    v.write(OUT/"day5d_project.zip",data)
    v.save_json(OUT/"manifest.json",frozen)
    target = OUT
    if samples:
        records.update(ds.load(samples,frozen,project,v.extract))
        require(all(x["input_ids"]==y["input_ids"] for x,y in zip(records["C"],records["D-B"]))
                and all(r["info"]["device"]=="Tesla T4" for k in frozen for r in records[k]),
                "Unexpected runtime or changed historical prompt tokens")
        target = OUT/"real"
    result = analyze(source,records)
    if samples:
        result["archive_sha256"] = sha256(samples.read_bytes()).hexdigest()
    costs = projections(frozen)
    v.save_json(OUT/"synthetic_costs.json",costs)
    v.save_json(target/"analysis.json",result)
    v.write(target/"report.md",report(result,costs,source,frozen,project).encode())
    print(project,{k:digest(d) for k,d in frozen.items()},len(costs),"dry runs")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples",type=Path)
    run(parser.parse_args().samples)
