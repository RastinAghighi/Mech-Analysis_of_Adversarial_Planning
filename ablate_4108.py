"""Day 4E. Fixed prospective controls for the 4108 observations."""
import argparse
from collections import Counter
import csv
from decimal import Decimal as D, InvalidOperation, ROUND_CEILING
from hashlib import sha256
from math import ceil
from statistics import mean

import json
from dataclasses import replace
import diagnose_sft as d
import difficulty
from base_swapper import digest, require
from blocksworld import OBJECTS, RULES, validate
from extraction import extract, STRICT, FORMAT
from mock_planner import solve
import openrouter_r1 as r1
import pilot
from prompts import IDENTITY, inverse, render_plan, render_prompt
import reversal as rv
import screen_sft as sc
import sft

EXPERIMENT = "sft-4e"
STAGES = dict(smoke=6,discovery=36,generalization=72,full=144)
CASES = {123:"discovery",413:"proxy for 395",99:"changed goal",376:"changed goal direction",
         178:"changed start",310:"second changed start",70:"permutation of 123",61:"new structure"}
PERM = dict(a="c",b="a",c="d",d="b")


def structure(p):
    return sha256(repr(difficulty.signatures(p)[1]).encode()).hexdigest()


def cases():
    with (sft.OUT/"real/split.csv").open(encoding="utf-8") as f:
        split = {r["problem"]:r for r in csv.DictReader(f)}
    held = {r["structural"] for r in split.values() if r["pool"]=="held"}
    require(len(held)==48,"Unexpected holdout")
    source = sft.problem(rv.DISCOVERY[1])
    require(structure(rv.reversed_problem(source)) in held,"Recheck 395 conflict")
    records = []
    for i,role in CASES.items():
        p = sft.problem(f"generated_basic/instance-{i}")
        q = rv.reversed_problem(p)
        key,back = structure(p),structure(q)
        require(split[p.id]["pool"]=="screen" and split[p.id]["structural"]==key and
                not {key,back}&held, f"Split conflict {p.id}")
        # Rebuild all physical facts from bottom-to-top towers.
        towers = difficulty.stacks(p)
        facts = {("handempty",)}
        for tower in towers:
            facts.update([("ontable",tower[0]),("clear",tower[-1])])
            facts.update(("on",x,y) for x,y in zip(tower[1:],tower))
        require(facts==p.initial and sorted("".join(towers))==sorted(p.objects),"Invalid start")
        a,b = solve(p),solve(q)
        require(a and b and p.goal.isdisjoint(q.goal) and
                all(validate(goal,plan).status=="valid" and difficulty.independent_length(goal)==len(plan)
                    for goal,plan in ((p,a),(q,b))),"Invalid diagnostic targets")
        repeat = validate(p,rv.PREFERRED)
        if i==413:
            require(p.initial==source.initial and p.goal<source.goal and len(source.goal-p.goal)==1,
                    "Expected one-fact change")
        if i==70:
            first = sft.problem(rv.DISCOVERY[0])
            for old,new in ((first.initial,p.initial),(first.goal,p.goal)):
                require({(k,*(PERM[x] for x in xs)) for k,*xs in old}==new,"Permutation mismatch")
        records.append(dict(problem=p.id,role=role,structural=key,reverse_structure=back,
                            towers=towers,initial=sorted(p.initial),goal=sorted(p.goal),reverse=sorted(q.goal),
                            shortest=a,reverse_shortest=b,repeat=repeat.status,repeat_reason=repeat.reason,
                            repeat_reversed=validate(q,rv.PREFERRED).status=="valid"))
    return records


def mappings():
    full = rv.candidates()[rv.CID]
    def change(keys):
        return {k:full[k] if k in keys else k for k in IDENTITY}
    result = {"original":dict(IDENTITY),"full-4108":change(IDENTITY),"on-only":change({"on"}),
              "full-except-on":change(IDENTITY.keys()-{"on"}),"objects-only":change(OBJECTS),
              "actions-only":change(RULES)}
    for m in result.values():
        inv = inverse(m)
        require(all(inv[m[k]]==k for k in IDENTITY),"Ambiguous partial rename")
    return result


def check_prompt(p,m):
    # Check every rendered fact, variable position and action against a one-pass
    # token expansion of the original. Leave natural language and variables alone.
    original = render_prompt(p).splitlines()
    actual = render_prompt(p,m).splitlines()
    require(len(original)==len(actual),"Prompt size mismatch")
    for old,line in zip(original,actual):
        label,sep,body = old.partition(": ")
        if sep or old.split(" ")[0] in RULES:
            tokens = (body if sep else old).split(" ")
            expected = " ".join(m.get(t.rstrip(","),t.rstrip(","))+("," if t.endswith(",") else "") for t in tokens)
            require(line==((label+sep) if sep else "")+expected,"Prompt substitution mismatch")
        else:
            require(old==line,"Changed instructions")
    for target in (p,rv.reversed_problem(p)):
        plan = solve(target)
        for policy in (STRICT,FORMAT):
            result = extract(target,render_plan(plan,m),m,policy)
            require(result["canonical_plan"]==list(map(list,plan)) and result["status"]=="valid" and
                    result["states"]==extract(target,render_plan(plan),IDENTITY,policy)["states"],
                    "Changed canonical trajectory")


def design():
    population, maps = cases(),mappings()
    names = list(maps)
    bodies = {}
    for r in population:
        p = sft.problem(r["problem"])
        for name,m in maps.items():
            check_prompt(p,m)
            bodies[p.id,name] = r1.payload(render_prompt(p,m),16384)
    jobs = []
    # Rotate conditions and alternate cases within each six-job block.
    blocks = [(i,n) for n in range(1,4) for i in range(2)] + [
              (i,n) for n in range(1,4) for i in range(2,8)]
    for i,n in blocks:
        r = population[i]
        for offset in range(6):
            name = names[(offset+i+2*(n-1))%6]
            job = dict(protocol="4108-v1",problem=r["problem"],structure=r["structural"],role=r["role"],
                       source=name,candidate_id=rv.CID,repetition=n,fingerprint=digest(maps[name]),
                       request=bodies[r["problem"],name],policy=FORMAT)
            jobs.append(dict(job,job_id="4e-"+digest(job)))
    require(len({j["job_id"] for j in jobs})==144,"Duplicate assignments")
    return dict(cases=population,maps=maps,symbol_order=list(IDENTITY),permutation=PERM,
                historical=list(rv.DISCOVERY),jobs=jobs)


def history():
    sc.check_history(pilot.RESULTS)
    rows = pilot.read_rows(pilot.RESULTS/"live.sft-4c.jsonl")
    require(digest(rows[:100])==d.PILOT_HASH,"Changed pilot")
    for name,n in (("control",50),("budget",30)):
        rows = pilot.read_rows(pilot.RESULTS/f"live.sft-4d-{name}.jsonl")
        require(len(rows)==n and all(r["manifest"]==d.FROZEN[name] for r in rows),"Missing Day 4D rows")
        frozen = json.loads((pilot.RESULTS/f"day4d/{name}.json").read_text(encoding="utf-8"))["jobs"]
        require(digest(frozen)==d.FROZEN[name],"Day 4D mismatch")
        sc.verify(rows,pilot.RESULTS/f"live.sft-4d-{name}-summary.json","live",frozen,
                  "live-"+d.FROZEN[name][:16],d.FROZEN[name])
    return rows


def forecast(todo,n,spent):
    prior = history()
    size = len(todo)
    bodies = [j["request"] for j in todo]
    prices = sft.costs(bodies,spent)
    avg = D(sum(r["usage"]["completion_tokens"] for r in prior))/len(prior)
    latency = mean(r["latency_s"] for r in prior)
    return dict(prices,planned=n,completed=n-size,remaining=size,prior_16k_mean_tokens=avg,
                historical_length_usd=r1.cost(prices["estimated_input"],size*avg),
                historical_mean_latency_s=latency,four_worker_minutes=round(ceil(size/4)*latency/60,2),
                ceiling=D(prices["upper_cumulative"]).quantize(D(".01"),rounding=ROUND_CEILING))


def fake(j,m,pattern):
    p = sft.problem(j["problem"])
    if pattern in "VITXEP":
        return sft.simulate(j,m,pattern)
    if pattern=="R":
        plan = solve(rv.reversed_problem(p))
    elif pattern=="S":
        plan = rv.PREFERRED
    elif pattern=="O":
        # Intentionally bind the wrong object in a legal action pair.
        plan = solve(replace(p,goal=frozenset({("on","b","c")})))
    elif pattern=="H":
        for fact in sorted(rv.reverse(p.goal)):
            plan = solve(replace(p,goal=frozenset([fact])))
            state = validate(p,plan).states[-1]
            if plan and not p.goal<=state and not rv.reverse(p.goal)<=state:
                break
        else:
            raise ValueError("No partial fixture")
    else:
        raise ValueError("Unknown fixture")
    def post(body):
        code,data,uid = r1.mock_response(p,m,0,body,0)
        data["choices"][0]["message"]["content"] = render_plan(plan,m)
        return code,data,uid
    return sc.planner_attempt(j,m,post)


def run(mode,stage,budget=None,workers=1,*,root=pilot.RESULTS,transport=None):
    from ablation_report import report
    require(mode in ("live","mock","dry-run") and stage in STAGES and 1<=workers<=4,"Invalid settings")
    require(mode=="mock" or (root==pilot.RESULTS and transport is None),"Mock overrides only")
    require(mode!="live" or budget is not None,"Explicit cumulative budget required")
    require(budget is None or (budget.is_finite() and budget>0),"Invalid budget")
    dry = mode=="dry-run"
    mode = "live" if dry else mode
    data = design()
    manifest = digest(data)
    run_id = mode+"-"+manifest[:16]
    folder = root/"day4e"
    out = folder/mode
    ledger_root = root if mode=="live" else out
    out.mkdir(parents=True,exist_ok=True)
    d.freeze(folder/"manifest.json",data)
    stem = pilot.stem_for(mode,EXPERIMENT)
    journal = ledger_root/f"{stem}.jsonl"
    checkpoint = ledger_root/f"{stem}-summary.json"
    pending = ledger_root/f"{mode}.pending"
    require(not pending.exists(),f"Unresolved reservations in {pending}")
    rows,spent,review = pilot.ledger(ledger_root,mode,stem)
    sc.verify(rows,checkpoint,mode,data["jobs"],run_id,manifest)
    selected = data["jobs"][:STAGES[stage]]
    before = len(rows)
    projection = forecast(selected[before:],len(selected),spent)
    projection.update(stage=stage,run_id=run_id,manifest=manifest,review=review)
    print("DRY" if dry else mode,pilot.encode(projection))
    if dry:
        d.freeze(out/f"dry-{stage}-{digest(pilot.encode(projection))[:12]}.json",projection)
    elif not review and before<len(selected):
        if mode=="mock" and budget is None:
            budget = D("6")
        require(D(projection["upper_cumulative"])<=budget,"Insufficient cumulative budget for stage")
        if mode=="live":
            transport = r1.live_transport()

        def reserve(i):
            j = selected[i]
            return dict(j,mode=mode,run_id=run_id,manifest=manifest,experiment=EXPERIMENT,attempt=i+1,
                        model=r1.MODEL,requested_provider=r1.PROVIDER,serving_provider=None,reported_usd=None,
                        budget_usd=budget,reserved_usd=pilot.maximum(j["request"]))

        def perform(i):
            j = selected[i]
            m = data["maps"][j["source"]]
            if mode=="mock" and transport is None:
                pattern = "VIRTXP"[i%6]
                if j["source"]=="full-4108" and j["problem"].endswith(("-123","-413","-99","-376")):
                    pattern = "S"
                if j["problem"].endswith("-99") and j["source"]=="on-only":
                    pattern = "H"
                if j["problem"].endswith("-123") and j["source"]=="objects-only":
                    pattern = "O"
                return fake(j,m,pattern)
            return sc.planner_attempt(j,m,transport)

        with pending.open("x",encoding="utf-8") as log:
            require(pilot.ledger(ledger_root,mode,stem)==(rows,spent,review),"Ledger changed. Review required.")
            spent,stop = pilot.dispatch(log,journal,rows,spent,budget,workers,len(selected),reserve,perform,True)
            rows = pilot.read_rows(journal)
            with checkpoint.open("w",encoding="utf-8") as f:
                pilot.persist(f,dict(run_id=run_id,manifest=manifest,attempts=len(rows),stop=stop,
                                     journal_digest=digest(rows),ledger_usd=spent))
            sc.verify(rows,checkpoint,mode,data["jobs"],run_id,manifest)
            _,total,review = pilot.ledger(ledger_root,mode,stem)
            require(total==spent,"Ledger mismatch")
        pending.unlink()
    if rows:
        report(out/f"{stage}-{min(len(rows),len(selected))}",data,selected,rows[:len(selected)],mode)
    print(stage,"new",len(rows)-before,"total",len(rows),"ledger",spent)
    if review:
        raise ValueError("Review required before further dispatch")
    return projection


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    for name in ("dry-run","mock","live"):
        modes.add_argument("--"+name,action="store_const",const=name,dest="mode")
    parser.add_argument("--stage",choices=STAGES,default="smoke")
    parser.add_argument("--workers",type=int,choices=range(1,5),default=1)
    parser.add_argument("--budget",help="Explicit cumulative USD ceiling")
    args = parser.parse_args()
    try:
        run(args.mode or "dry-run",args.stage,D(args.budget) if args.budget else None,args.workers)
    except (ValueError,InvalidOperation,OSError,KeyError) as exc:
        parser.error(str(exc))
