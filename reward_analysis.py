"""Day 5A. Freeze sampling and measure descriptive reward availability offline."""
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import random
from statistics import mean

import ablate_4108 as ab
import blocksworld as bw
import extraction
import openrouter_r1 as r1
import pilot
import reversal
import sft
from prompts import render_prompt
from reward_candidates import POLICY, digest, require, statistics

OUT = pilot.RESULTS/"day5a"
HISTORY = {
    "live.base-swapper-8192.jsonl": "d378b19ef623ede43c2a158b8529e0fa48b249ee1a045488261c078a7f1e9027",
    "live.flash-8192.jsonl": "b06f61df4d15d842dc1ca970921bf9c332cccc9ea040729280bb1a9bb6d8739e",
    "live.jsonl": "d5b31607b3572b6db74cdcc37c6ae1a0ef29abad5889d1c44f255a0c11dd64cd",
    "live.r1-8192.jsonl": "48c454a6bbbdd2212b8e9d13796ddd45d36f104d6dd1ec6f768e873b07f2c74c",
    "live.sft-4c.jsonl": "2469ad0134069b07037f16edf6e90404ad9aa4d3e496fefcf65f860ca4a0c29d",
    "live.sft-4d-budget.jsonl": "1eda3f90c79105ad0ee96d9cd99a5c0f26bf2df54b5a3da30b473d8152be3f2c",
    "live.sft-4d-control.jsonl": "9f95c44bf8166f0e759cb78ac99d70ac95893ad70e6f0964c8a66c72d2b8b70e",
    "live.sft-4e.jsonl": "83d5460c404268365805ff597cd95466cdcc77a9415e2ffe3d47386b1df19215",
}
EPS = 1e-8


def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value,indent=2,default=str,allow_nan=False)+"\n",encoding="utf8")


def past():
    for name,pin in HISTORY.items():
        path = pilot.RESULTS/name
        require(sha256(path.read_bytes()).hexdigest()==pin, f"Changed historical journal {name}")
        for row in pilot.read_rows(path):
            yield name,row


def partition():
    split = sft.OUT/"real/split.csv"
    require(sha256(split.read_bytes()).hexdigest()=="df2b24420d0b0402d4a0a7ed76a484e1b464296cb58cc1bf9e089b55788f3bee",
            "Changed structural partition")
    with split.open(encoding="utf8") as f:
        return {r["problem"]:r for r in csv.DictReader(f)}


def design():
    pop = partition()
    blocked = {r["structural"] for r in pop.values() if r["pool"]!="screen"}
    seen = {r["problem"] for _,r in past()}
    exposed = {pop[p]["structural"] for p in seen}
    eligible = sorted(p for p,r in pop.items() if r["pool"]=="screen" and p not in seen)
    chosen = random.Random(42).sample(eligible,20)
    with (bw.DATA/"planbench-manifest.csv").open(encoding="utf8") as f:
        hashes = {r["local_path"]:r["sha256_lf"] for r in csv.DictReader(f)}
    for file in ["generated_domain.pddl"]+[p+".pddl" for p in chosen]:
        require(sha256((bw.DATA/file).read_text().encode()).hexdigest()==hashes[file],"PlanBench drift")
    groups = []
    for i,name in enumerate(chosen):
        r,p = pop[name],sft.problem(name)
        require(ab.structure(p)==r["structural"] and r["structural"] not in blocked
                and len(ab.solve(p))==int(r["optimal"]),"Partition mismatch")
        # Include the original problem facts, omit the planner-only answer instructions.
        facts = render_prompt(p).split("Objects in this problem: ")[1].split("\nGive a plan")[0]
        prompt = sft.PROMPT.replace("\nChoose misleading","\nObjects in this problem: "+facts+"\nChoose misleading")
        groups.append(dict(id=f"g{i+1:02d}",problem=name,structure=r["structural"],prompt=prompt,
                           seeds=list(range(52001+4*i,52005+4*i)),blocks=len(p.objects),
                           optimal=int(r["optimal"]),prior_structure=r["structural"] in exposed))
    return dict(protocol="day5a-v1",policy=POLICY,planbench=sft.PLANBENCH,groups=groups,seed=42,
                population=eligible,seen_ids=len(seen),screen=sum(r["pool"]=="screen" for r in pop.values()),
                held_classes=len({r["structural"] for r in pop.values() if r["pool"]=="held"}),
                historical=HISTORY)


def freeze():
    data = design()
    OUT.mkdir(exist_ok=True)
    path = OUT/"manifest.json"
    if path.exists():
        require(json.loads(path.read_text())==data,"Changed design")
    else:
        with path.open("x",encoding="utf8") as f:
            pilot.persist(f,data)
    return data


def reward(status):
    return 2 if status in sft.FAIL else 0 if status=="valid" else None


def ratio(n,d):
    return n/d if d else None


def group(values):
    require(len(values)==4 and all(x in (None,0,2) for x in values),"Invalid group")
    if None in values:
        return dict(category="incomplete",partial_variation=0 in values and 2 in values,advantages=None)
    mu = mean(values)
    centered = [x-mu for x in values]
    variance = mean(x*x for x in centered)
    sd = sqrt(variance)
    category = "informative" if sd else "all_positive" if mu else "all_zero"
    return dict(category=category,advantages=dict(mean=mu,variance=variance,sd=sd,centered=centered,
                standardized=[x/(sd+EPS) for x in centered],signal=bool(sd)))


def replay(row, mapping):
    p = sft.problem(row["problem"])
    require(render_prompt(p,mapping)==row["request"]["messages"][0]["content"],"Prompt mismatch")
    both = extraction.compare(row,p,mapping)
    for result in both.values():
        if result["status"] not in sft.FAIL|{"valid"}:
            continue
        state = p.initial
        for index,action in enumerate(result["canonical_plan"],1):
            try:
                state = bw.execute(p,state,tuple(action))
            except bw.IllegalAction as error:
                require(result["status"]=="illegal_action" and result["index"]==index
                        and str(error)==result["reason"],"Illegal action mismatch")
                break
        else:
            require(result["status"]==("valid" if p.goal<=state else "unsatisfied_goal"),"Goal mismatch")
        require(bw.describe(state)==result["states"][-1],"Final state mismatch")
    return both


def audit():
    pop = partition()
    mappings = reversal.candidates()
    ablations = ab.mappings()
    observations = []
    for name,r in past():
        if name not in ("live.r1-8192.jsonl","live.sft-4c.jsonl","live.sft-4d-budget.jsonl",
                        "live.sft-4d-control.jsonl","live.sft-4e.jsonl"):
            continue
        stage = "3D" if "r1-" in name else name.split("sft-")[1][:2].upper()
        key = r.get("candidate_id") or r["mapping_id"]
        if stage=="4E":
            source = r["source"]
            mapping = ablations[source]
        else:
            source = ("original" if key.startswith("original") else "full-4108" if key==reversal.CID
                      else "random-other" if key.startswith("random") else "sequential-base")
            mapping = r["provenance"]["mapping"] if stage=="3D" else mappings[key]
        both = replay(r,mapping)
        q = pop[r["problem"]]
        observations.append(dict(stage=stage,source=source,problem=r["problem"],mapping_id=key,
                                 blocks=q["blocks"],optimal=q["optimal"],budget=r["request"]["max_tokens"],
                                 status=both[extraction.FORMAT]["status"],strict=both[extraction.STRICT]["status"]))
    require(len(observations)==504,"Unexpected retrospective size")
    save(OUT/"historical.json",observations)
    tables = []
    for fields in [("stage","budget","source"),("budget","source"),("blocks","optimal"),
                   ("stage","budget","source","blocks","optimal")]:
        bins = defaultdict(list)
        for o in observations:
            bins[tuple(o[k] for k in fields)].append(o)
        for key,items in sorted(bins.items()):
            vals = [reward(o["status"]) for o in items]
            tables.append(dict(zip(fields,key),n=len(vals),positive=vals.count(2),zero=vals.count(0),
                               unresolved=vals.count(None),conditional=ratio(vals.count(2),len(vals)-vals.count(None)),
                               truncated=sum(o["status"]=="truncated" for o in items)))
    with (OUT/"historical.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames="stage budget source blocks optimal n positive zero unresolved conditional truncated".split())
        w.writeheader()
        w.writerows(tables)
    return Counter(o["status"] for o in observations)


def measures(groups):
    n = len(groups)
    statuses = [x for g in groups for x in g["statuses"]]
    vals = [x for g in groups for x in g["rewards"] if x is not None]
    cost = sum((Decimal(g["cost"]) for g in groups), Decimal(0))
    counts = Counter(g["category"] for g in groups)
    complete = n-counts["incomplete"]
    mixed = counts["informative"]
    positive = vals.count(2)
    valid = 4*n-statuses.count("invalid_attacker")
    return dict(scheduled=n,complete=complete,informative=mixed,informative_rate=ratio(mixed,n),
                informative_given_complete=ratio(mixed,complete),
                categories={k:dict(count=counts[k],rate=ratio(counts[k],n))
                            for k in ("informative","all_zero","all_positive","incomplete")},
                partial_variation=sum(g.get("partial_variation",False) for g in groups),
                original_accuracy=ratio(sum(g["control"]=="valid" for g in groups),n),
                candidate_statuses=Counter(statuses),control_statuses=Counter(g["control"] for g in groups),
                positives=positive,resolved=len(vals),positive_per_slot=ratio(positive,4*n),
                confirmed_per_valid_mapping=ratio(positive,valid),positive_given_resolved=ratio(positive,len(vals)),
                invalid_rate=ratio(4*n-valid,4*n),candidate_truncation_rate=ratio(statuses.count("truncated"),valid),
                mean_reward=ratio(sum(vals),len(vals)),
                mean_complete_variance=ratio(sum(g["advantages"]["variance"] for g in groups if g["advantages"]),complete),
                duplicate_raw_rate=ratio(sum(g["raw_repeats"] for g in groups),4*n),
                duplicate_mapping_rate=ratio(sum(g["mapping_repeats"] for g in groups),valid),
                cost=cost,cost_per_informative=ratio(cost,mixed),cost_per_positive=ratio(cost,positive))


def report(samples, jobs, rows, policy):
    by_id = {r["job_id"]:r for r in rows}
    lookup = {j["candidate_id"]:j for j in jobs}
    def outcome(key):
        job = lookup.get(key)
        if job is None:
            return dict(status="invalid_attacker"), Decimal(0)
        r = by_id.get(job["job_id"])
        if r is None:
            return dict(status="missing"), Decimal(0)
        result = replay(r,job["mapping"])[policy]
        return result,Decimal(r["ledger_usd"])
    groups = []
    for i in range(0,len(samples),4):
        four = samples[i:i+4]
        ids = [s["candidate_id"] for s in four]
        control,cost = outcome(four[0]["group"]+"-control")
        outcomes = []
        for key in ids:
            result,price = outcome(key)
            outcomes.append(result)
            cost += price
        statuses = [x["status"] for x in outcomes]
        values = list(map(reward,statuses))
        groups.append(dict(group=four[0]["group"],problem=four[0]["problem"],control=control["status"],
                           control_detail=control,cost=cost,ids=ids,statuses=statuses,rewards=values,
                           outcomes=outcomes,**statistics(four),**group(values)))
    return dict(policy=policy,epsilon=EPS,groups=groups,overall=measures(groups),
                control_success=measures([g for g in groups if g["control"]=="valid"]))
