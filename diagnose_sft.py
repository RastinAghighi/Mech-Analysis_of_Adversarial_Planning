"""Frozen Day 4D controls and completion-cap diagnostics. Offline by default."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal as D, InvalidOperation, ROUND_CEILING
from hashlib import sha256
import json
import random
from statistics import mean

from base_swapper import digest, require
import difficulty
import openrouter_r1 as r1
import pilot
from prompts import IDENTITY
import screen_sft as sc
import sft
from diagnostic_report import report

PARENT = "live-66754d1fcb3e1a75"
PILOT_HASH = "ddea4aedbee360a36d988a2d62644d08f7c3005488f341f0a398918df0f4b60b"
SEED = 42
PROTOCOL = "day4d-v1"
STAGES = {"control-smoke":(5,0), "control":(50,0), "budget-smoke":(0,3),
          "budget":(0,30), "all":(50,30)}
NAMES = ("control","budget")
CONDITIONS = ("original",*sc.SOURCES)
FROZEN = {"control":"75318dd77d739287e1c87e67a3074d4cf8df13205eb7b66abb8d989252ecdaa1",
          "budget":"c54c17618ec86ef68a503ba8faaf3858b53f0fd60f221c258294dcd09b851a85"}


def select(metadata, seed=SEED):
    """Use only problem IDs and optimal lengths. Fill quotas before any fallback."""
    rng = random.Random(seed)
    chosen, deficits, fallback = [], [], []
    for low,high,n in ((2,6,3),(8,8,3),(10,10,3),(12,999,1)):
        pool = sorted(k for k,length in metadata.items() if low <= length <= high)
        chosen.extend(rng.sample(pool,min(n,len(pool))))
        deficits.extend([(low,high)]*max(0,n-len(pool)))
    for low,high in deficits:
        name = min(set(metadata)-set(chosen), key=lambda k:(max(low-metadata[k],metadata[k]-high,0),k))
        chosen.append(name)
        fallback.append(dict(stratum=[low,high],problem=name))
    return chosen, fallback


def build():
    sc.check_history(pilot.RESULTS)
    candidates, frozen, flags = sc.load()
    journal = pilot.read_rows(pilot.RESULTS/"live.sft-4c.jsonl")
    sc.verify(journal,pilot.RESULTS/"live.sft-4c-summary.json","live",frozen,PARENT)
    parent = journal[:100]
    require(digest(parent)==PILOT_HASH, "Day 4C pilot records changed")
    jobs = frozen[:100]
    by_problem = defaultdict(dict)
    with (sft.OUT/"real/split.csv").open(encoding="utf-8") as f:
        split = {r["problem"]:r for r in csv.DictReader(f)}
    mappings = {"original":IDENTITY}
    for j in jobs:
        name = j["problem"]
        row = split[name]
        key = sha256(repr(difficulty.signatures(sft.problem(name))[1]).encode()).hexdigest()
        require(row["pool"]=="screen" and row["development"]=="False" and
                key==row["structural"]==j["structural"], "Unverified screening structure")
        by_problem[name][j["source"]] = j
        mappings[j["candidate_id"]] = candidates[j["candidate_id"]]["mapping"]
    require(len(by_problem)==len({j["structural"] for j in jobs})==50, "Expected 50 distinct pilot classes")
    lengths = {p:v["R-Sw"]["optimal"] for p,v in by_problem.items()}
    chosen, fallback = select(lengths)
    order = chosen + sorted(set(lengths)-set(chosen))
    selection, control, budget = [], [], []
    for name in order:
        pair = by_problem[name]
        rand,base = (pair[k] for k in sc.SOURCES)
        meta = {k:rand[k] for k in ("problem","blocks","optimal","structural")}
        require(all(base[k]==v for k,v in meta.items()), "Unmatched Day 4C metadata")
        links = {k:pair[k]["job_id"] for k in sc.SOURCES}
        record = dict(meta, parent_run=PARENT, parent_manifest=sc.MANIFEST, pilot_digest=PILOT_HASH,
                      parents=links, protocol=PROTOCOL, seed=SEED, policy=sc.FORMAT)
        body = sft.request(rand, IDENTITY)
        original = dict(record,source="original",candidate_id="original",fingerprint=digest(IDENTITY),request=body)
        sc.audit_job(original, IDENTITY)
        original["job_id"] = "4d-"+digest(original)
        control.append(original)
        if name in chosen:
            selection.append(dict(meta,random=rand["candidate_id"],base=base["candidate_id"],parents=links))
            for low in (original,rand,base):
                request = low["request"] | {"max_tokens":16384}
                require(request==r1.payload(request["messages"][0]["content"],16384), "Unexpected 16k settings")
                new = dict(record,source=low["source"],candidate_id=low["candidate_id"],
                           fingerprint=low["fingerprint"],request=request,baseline_id=low["job_id"])
                budget.append(dict(new,job_id="4d-"+digest(new)))
    require(len({j["job_id"] for j in jobs+control+budget})==180,"Duplicate job")
    return dict(batches=dict(control=control,budget=budget), mappings=mappings, flags=flags,
                pilot=jobs, parent=parent, selection=dict(seed=SEED,selected=selection,
                fallback=fallback,population=Counter(lengths.values())))


def freeze(path, value):
    if path.exists():
        require(json.loads(path.read_text(encoding="utf-8"))==json.loads(pilot.encode(value)),
                f"Frozen artifact mismatch in {path}")
    else:
        with path.open("x",encoding="utf-8") as f:
            pilot.persist(f,value)


def forecast(todo, planned, spent, parent):
    bodies = [j["request"] for j in todo]
    prices = sft.costs(bodies,spent)
    # Reprice at the pilot's pooled mean output, then double it only for 16k jobs.
    avg = D(sum(r["usage"]["completion_tokens"] for r in parent))/len(parent)
    def scenario(multiplier):
        return sum((r1.cost(pilot.bounds(b)[0],min(b["max_tokens"],avg*(multiplier if b["max_tokens"]==16384 else 1)))
                    for b in bodies),D(0))
    return dict(prices,planned=planned,completed=planned-len(todo),remaining=len(todo),
                minimum=D(prices["upper_cumulative"]).quantize(D(".01"),rounding=ROUND_CEILING),
                pilot_mean_tokens=avg,pilot_length_cost=scenario(1),double_length_16k_cost=scenario(2),
                latency_proxy_s=round(mean(r["latency_s"] for r in parent)*len(todo),2))


def execute(mode,stage,budget=None,workers=1,*,root=pilot.RESULTS,inputs=None,transport=None):
    require(mode in ("dry-run","mock","live") and stage in STAGES and 1<=workers<=4,"Invalid settings")
    require(mode=="mock" or (root==pilot.RESULTS and inputs is None and transport is None),"Mock overrides only")
    require(mode!="live" or budget is not None,"Live requires explicit cumulative --budget")
    require(budget is None or (budget.is_finite() and budget>0),"Invalid budget")
    dry = mode=="dry-run"
    mode = "live" if dry else mode
    folder = root/"day4d"
    out = folder/mode
    ledger_root = root if mode=="live" else out
    pending = ledger_root/f"{mode}.pending"
    require(not pending.exists(),f"Unresolved reservations in {pending}")
    data = build() if inputs is None else inputs
    out.mkdir(parents=True,exist_ok=True)
    manifests = {}
    for name,batch in data["batches"].items():
        manifests[name] = digest(batch)
        require(manifests[name]==FROZEN[name],f"Changed {name} protocol or assignments")
        freeze(folder/f"{name}.json",dict(manifest=manifests[name],jobs=batch))
    freeze(folder/"selection.json",data["selection"])
    ids = {k:mode+"-"+v[:16] for k,v in manifests.items()}
    stems = {k:pilot.stem_for(mode,"sft-4d-"+k) for k in NAMES}
    def checkpoint(k):
        return ledger_root/(stems[k]+"-summary.json")

    def read():
        groups,spent,blocked = {},D(0),False
        for k in NAMES:
            rows,total,review = pilot.ledger(ledger_root,mode,stems[k])
            sc.verify(rows,checkpoint(k),mode,data["batches"][k],ids[k],manifests[k])
            groups[k] = rows
            spent = total if mode=="live" else spent+total
            blocked |= review
        return groups,spent,blocked

    groups,spent,blocked = read()
    targets = {k:data["batches"][k][:n] for k,n in zip(NAMES,STAGES[stage])}
    todo = [j for k in NAMES for j in targets[k][len(groups[k]):]]
    projection = forecast(todo,sum(STAGES[stage]),spent,data["parent"])
    projection.update(stage=stage,ids=ids,review=blocked)
    print("DRY" if dry else mode, pilot.encode(projection))
    if dry:
        freeze(out/f"dry-{stage}-{digest(pilot.encode(projection))[:12]}.json",projection)
    elif todo and not blocked:
        if mode=="mock" and budget is None:
            budget = D("4")
        require(D(projection["upper_cumulative"])<=budget,"Insufficient cumulative budget for stage")
        if mode=="live":
            transport = r1.live_transport()
        with pending.open("x",encoding="utf-8") as log:
            require(read()==(groups,spent,blocked),"Ledger changed. Review before resuming.")
            for k in NAMES:
                batch,rows = targets[k],groups[k]
                if len(rows)>=len(batch):
                    continue
                def reserve(i):
                    j = batch[i]
                    return dict(j,mode=mode,run_id=ids[k],manifest=manifests[k],experiment="sft-4d-"+k,
                                attempt=i+1,model=r1.MODEL,requested_provider=r1.PROVIDER,serving_provider=None,
                                reported_usd=None,budget_usd=budget,reserved_usd=pilot.maximum(j["request"]))
                def perform(i):
                    j = batch[i]
                    mapping = data["mappings"][j["candidate_id"]]
                    if mode=="mock" and transport is None:
                        return fixture(j,mapping,i if k=="control" else i//3,k=="budget")
                    return sc.planner_attempt(j,mapping,transport)
                journal = ledger_root/(stems[k]+".jsonl")
                spent,stop = pilot.dispatch(log,journal,rows,spent,budget,workers,len(batch),reserve,perform,True)
                saved = pilot.read_rows(journal)
                with checkpoint(k).open("w",encoding="utf-8") as f:
                    pilot.persist(f,dict(run_id=ids[k],manifest=manifests[k],attempts=len(saved),
                                         journal_digest=digest(saved),ledger_usd=spent,stop=stop))
                if stop!="complete":
                    break
            groups,actual,blocked = read()
            require(actual==spent,"Settlement mismatch")
        pending.unlink()
    observations = data["parent"] if mode=="live" else mock_parent(data)
    counts = [len(groups[k]) for k in NAMES]
    destination = out/f"control-{counts[0]}-budget-{counts[1]}"
    report(destination,mode,ids,data,observations,groups)
    print("Recorded",counts,"ledger USD",spent,destination)
    if blocked:
        raise ValueError("Review required. Dispatch blocked. Inspect journal incidents.")
    return projection


def fixture(j,mapping,index,high):
    # Exercise all nine core transitions plus an unresolved output per condition.
    i = (index+CONDITIONS.index(j["source"]))%10
    pattern = ("VITVUTVITX" if high else "VPVIUUTTTX")[i]
    return sft.simulate(j,mapping,pattern)


def mock_parent(data):
    index = {j["problem"]:i for i,j in enumerate(data["batches"]["control"])}
    rows = []
    for i,j in enumerate(data["pilot"]):
        r = fixture(j,data["mappings"][j["candidate_id"]],index[j["problem"]],False)
        rows.append(dict(j,**r,attempt=i+1,run_id="synthetic-parent",ledger_usd="0") | {"latency_s":None})
    return json.loads(pilot.encode(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    for mode in ("mock","live","dry-run"):
        group.add_argument("--"+mode,action="store_const",const=mode,dest="mode")
    parser.add_argument("--stage",choices=STAGES,default="all")
    parser.add_argument("--budget",help="Cumulative project USD ceiling")
    parser.add_argument("--workers",type=int,choices=range(1,5),default=1)
    args = parser.parse_args()
    try:
        execute(args.mode or "dry-run",args.stage,D(args.budget) if args.budget is not None else None,args.workers)
    except (ValueError,InvalidOperation,KeyError,OSError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
