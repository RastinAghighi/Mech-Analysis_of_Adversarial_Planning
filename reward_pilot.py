"""Day 5A offline reward pilot. No reviewed live route at the proposed cap."""
import argparse
from decimal import Decimal as D, ROUND_CEILING
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo
import tempfile

import deepseek
import extraction
import mock_planner
import openrouter_r1 as r1
import pilot
import reward_analysis as ra
import reward_candidates as rc
import sft
from prompts import IDENTITY, SYNTHETIC, render_prompt, render_plan
from reward_candidates import digest, require

ROOT = Path(__file__).resolve().parent
FILES = ["attacker.py","prompts.py","blocksworld.py","reward_candidates.py",
         "data/generated_domain.pddl","data/LICENSE","manifest.json"]
MODELS = {"r1":r1.MODEL,"flash":deepseek.FLASH,"pro":deepseek.PRO}
STAGES = {"smoke":1,"pilot":5,"full":20}
LIMIT = 32768


def bundle(manifest, folder):
    folder.mkdir(exist_ok=True,parents=True)
    archive = folder/"day5_project.zip"
    with ZipFile(archive,"w") as z:
        for name in FILES:
            data = (pilot.encode(manifest).encode() if name=="manifest.json" else
                    (ROOT/name).read_bytes().replace(b"\r\n",b"\n"))
            z.writestr(ZipInfo(name),data)
    return sha256(archive.read_bytes()).hexdigest()


def unpack(inputs, working, project):
    found = [p for p in inputs.rglob("*.zip") if p.name == "day5_project.zip"]
    if len(found) != 1:
        raise ValueError("Attach exactly one intact day5_project.zip (keep the inner ZIP intact). Found "+str(len(found)))
    archive = found[0]
    with ZipFile(archive) as z:
        missing = set(FILES)-set(z.namelist())
        if missing:
            raise ValueError("Missing project files: "+str(sorted(missing)))
        if sorted(z.namelist()) != sorted(FILES) or sha256(archive.read_bytes()).hexdigest() != project:
            raise ValueError("Unexpected archive members or changed project digest")
        dest = Path(tempfile.mkdtemp(prefix="day5-",dir=working))
        for name in FILES:
            target = dest/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(z.read(name))
        return dest


def request(planner,p,m):
    require(planner in MODELS,"Unsupported reward model")
    prompt = render_prompt(p,m)
    if planner=="r1":
        # Offline projection only. The live client still rejects >16384.
        return dict(r1.payload(prompt,16384),max_tokens=LIMIT)
    return deepseek.payload(MODELS[planner],prompt,LIMIT)


def jobs(planner, samples):
    result = []
    for i in range(0,len(samples),4):
        four = samples[i:i+4]
        a = four[0]
        require([s["sample"] for s in four]==[1,2,3,4] and
                all((s["group"],s["problem"],s["prompt"])==(a["group"],a["problem"],a["prompt"])
                    for s in four),"Incompatible reward group")
        p = sft.problem(a["problem"])
        ids = [(a["group"]+"-control",IDENTITY,0)]
        ids += [(s["candidate_id"],s["validation"]["mapping"],s["sample"]) for s in four]
        for key,m,j in ids:
            if m is None:
                continue
            # Check the actual task. A reversed diagnostic goal can already
            # hold at the start and is not part of this experiment.
            plan = mock_planner.solve(p)
            for policy in (extraction.STRICT,extraction.FORMAT):
                trace = extraction.extract(p,render_plan(plan,m),m,policy)
                require(trace["status"]=="valid" and trace["canonical_plan"]==list(map(list,plan))
                        and trace["states"]==[ra.bw.describe(s) for s in ra.bw.validate(p,plan).states],
                        "Changed symbolic trajectory")
            job = dict(group=a["group"],problem=p.id,candidate_id=key,sample=j,mapping=m,
                       provider=r1.PROVIDER if planner=="r1" else deepseek.HOST,
                       request=request(planner,p,m),history=digest(four))
            result.append(dict(job,job_id=digest(job)))
    require(len({j["job_id"] for j in result})==len(result),"Duplicate job")
    return result


def price(planner,inputs,outputs):
    if planner=="r1":
        return r1.cost(inputs,outputs)
    return deepseek.costs(MODELS[planner],inputs,outputs)["peak"]


def forecast(planner,stage,design,selected=None):
    n = STAGES[stage]
    _,spent,review = pilot.ledger(pilot.RESULTS,"live","live.day5a")
    require(not review and not (pilot.RESULTS/"live.pending").exists(),"Live ledger review required")
    if selected is None:
        # Only for size estimation. These are never dispatched or recorded as samples.
        bodies = [request(planner,sft.problem(g["problem"]),m)
                  for g in design["groups"][:n] for m in [IDENTITY]+[SYNTHETIC]*4]
    else:
        bodies = [j["request"] for j in selected]
    inputs = sum(pilot.bounds(b)[0] for b in bodies)
    # Before samples exist use an explicit conditional envelope, not a promise
    # that there is an upper bound on the size of a generated identifier.
    bounds = [pilot.bounds(b)[1] if selected is not None or i%5==0 else 4096+256
              for i,b in enumerate(bodies)]
    count = len(bodies)
    upper = price(planner,sum(bounds),count*LIMIT)
    if selected is not None:
        require(upper==sum(pilot.maximum(b) for b in bodies),"Reservation mismatch")
    nominal = price(planner,inputs,count*1024)
    previous = [r for _,r in ra.past() if r["model"]==MODELS[planner]]
    cap = max(r["request"]["max_tokens"] for r in previous)
    lengths = [r["usage"]["completion_tokens"] for r in previous if r["request"]["max_tokens"]==cap]
    avg = D(sum(lengths))/len(lengths)
    scenario = price(planner,inputs,avg*count)
    return dict(planner=planner,stage=stage,model=MODELS[planner],live_ready=False,groups=n,
                provider=r1.PROVIDER if planner=="r1" else deepseek.HOST,
                input_assumption=("Illustrative SYNTHETIC lengths, conditional upper envelope of 4096 prompt bytes per candidate plus 256 overhead"
                                  if selected is None else "Actual serialized prompt bytes plus 256 overhead"),
                capacity_only=selected is None,maximum_requests=n*5,dispatchable=None if selected is None else count,
                estimated_input=inputs,upper_input=sum(bounds),peak_context_estimate=max(bounds)+LIMIT,
                maximum_output=LIMIT*count,nominal_usd=nominal,history_limit=cap,history_n=len(lengths),
                historical_mean=avg,historical_scenario_usd=scenario,upper_additional=upper,ledger=spent,
                ceiling=(spent+upper).quantize(D(".01"),rounding=ROUND_CEILING),
                scale_usd={k:{str(i):cost*i/n for i in (1,100,1000)}
                           for k,cost in [("nominal",nominal),("history",scenario),("upper",upper)]})


def simulate(job,pattern=None):
    # Control then four samples. The same scripted outcomes test all client shapes.
    index = int(job["group"][1:])-1
    pattern = pattern or ("VVIVU","VVVVV","VIUIU","VVIVV","VVTIV","IVPVU","VVXVV")[index%7][job["sample"]]
    p,m,b = sft.problem(job["problem"]),job["mapping"],job["request"]
    router = b["model"]==r1.MODEL

    def reply(body):
        if pattern=="E":
            raise TimeoutError
        code,data,_ = mock_planner.fixture(p,m,0,body)
        plan = mock_planner.solve(p)
        text = render_plan(plan,m)
        if pattern=="I":
            text = render_plan([("put-down",p.objects[0])],m)
        elif pattern=="U":
            text = render_plan(plan[:-1],m)
        elif pattern=="P":
            text = text.replace("(","").replace(")","")
        elif pattern=="X":
            text = "invalid answer"
        choice = data["choices"][0]
        choice["message"]["content"] = text
        usage = data["usage"]
        if pattern=="T":
            choice["finish_reason"]="length"
            usage.update(completion_tokens=LIMIT,total_tokens=usage["prompt_tokens"]+LIMIT)
        data["id"] = "mock-"+job["job_id"]
        if router:
            data["provider"]="DeepInfra"
            usage["cost"]=float(r1.cost(usage["prompt_tokens"],usage["completion_tokens"]))
        return code,data,data["id"]

    return deepseek.attempt(p,m,b,reply,router_account=r1.account if router else None)


def dispatch(folder,planner,design,selected,workers,budget,perform=simulate):
    require(1<=workers<=4 and budget.is_finite() and budget>0,"Invalid budget or workers")
    require(len({j["job_id"] for j in selected})==len(selected) and
            all(j["request"]["model"]==MODELS[planner] and j["request"]["max_tokens"]==LIMIT
                and j["job_id"]==digest({k:v for k,v in j.items() if k!="job_id"}) for j in selected),
            "Duplicate or changed jobs")
    folder.mkdir(exist_ok=True,parents=True)
    pending = folder/"mock.pending"
    stem = "mock.reward"
    journal = folder/(stem+".jsonl")
    checkpoint = folder/(stem+"-summary.json")
    require(not pending.exists(),"Pending mock reservations")
    rows,spent,review = pilot.ledger(folder,"mock",stem)
    run_id = "mock-"+digest([design,planner,MODELS[planner],selected[0]["provider"],LIMIT,
                            selected[0]["history"]])[:16]
    if rows or checkpoint.exists():
        require(checkpoint.exists(),"Missing checkpoint")
        meta = json.loads(checkpoint.read_text())
        require(meta["journal_digest"]==digest(rows) and meta["run_id"]==run_id and
                meta["attempts"]==len(rows) and D(meta["ledger_usd"])==spent,"Journal changed")
    def verify(records):
        require(len({r["completion_id"] for r in records})==len(records) and
                len({r["job_id"] for r in records})==len(records),"Duplicate completion or job")
        for row,j in zip(records,selected):
            require(row["run_id"]==run_id and all(row[k]==v for k,v in j.items())
                    and row["returned_model"]==MODELS[planner] and row["completion_id"]
                    and (planner!="r1" or (row.get("serving_provider") or "").lower()==r1.PROVIDER),
                    "Changed job or unverified response")
    require(not review,"Review required")
    verify(rows)
    before = len(rows)
    if before<len(selected):
        def reserve(i):
            j = selected[i]
            return dict(j,attempt=i+1,mode="mock",experiment="reward",run_id=run_id,
                        reserved_usd=pilot.maximum(j["request"]))
        with pending.open("x",encoding="utf8") as log:
            require(pilot.ledger(folder,"mock",stem)==(rows,spent,False),"Ledger changed")
            spent,stop = pilot.dispatch(log,journal,rows,spent,budget,workers,len(selected),reserve,
                                        lambda i:perform(selected[i]),planner=="r1")
            rows = pilot.read_rows(journal)
            if stop!="review required":
                verify(rows)
            with checkpoint.open("w") as f:
                pilot.persist(f,dict(run_id=run_id,journal_digest=digest(rows),attempts=len(rows),
                                     ledger_usd=spent,stop=stop))
            require(pilot.ledger(folder,"mock",stem)[:2]==(rows,spent),"Ledger mismatch")
        pending.unlink()
        require(stop!="review required","Review required")
    return rows[:len(selected)],len(rows)-before


def run(mode="dry-run",stage="smoke",planner="r1",workers=1,budget=D("20"),samples=None,folder=ra.OUT):
    require(mode in ("mock","dry-run","live") and planner in MODELS and stage in STAGES and
            1<=workers<=4,"Unsupported settings")
    require(mode!="live","Live disabled. No reviewed 32768-token route. Do not substitute a lower cap.")
    design = ra.freeze()
    project = bundle(design,folder)
    n = STAGES[stage]*4
    if mode=="mock":
        require(samples is None,"No imported generations in mock mode")
        records = rc.generate(design,folder/"mock"/project[:16],project,count=n)[:n]
    elif samples is not None:
        records = rc.read(samples)
        rc.check(records,design,"hf",project)
        require(len(records)==80,"Expected complete 80-sample HF export")
        records = records[:n]
    else:
        records = None
    selected = jobs(planner,records) if records else None
    if mode=="dry-run":
        value = forecast(planner,stage,design,selected)
        value.update(manifest=digest(design),project=project,samples=digest(records) if records else None)
        out = folder/"dry"/(digest(records)[:16] if records else "capacity")
        ra.save(out/f"{planner}-{stage}.json",value)
        if selected:
            ra.save(out/f"{planner}-{stage}-jobs.json",selected)
            ra.save(out/f"{stage}-validity.json",rc.statistics(records))
        return value
    target = folder/"mock"/project[:16]/planner
    rows,new = dispatch(target,planner,design,selected,workers,budget)
    result = dict(mode="mock",planner=planner,scheduled=len(selected),completed=len(rows),
                  policy_stats=rc.statistics(records),manifest=digest(design))
    for policy in (extraction.FORMAT,extraction.STRICT):
        result[policy] = ra.report(records,selected,rows,policy)
    ra.save(target/f"{stage}.json",result)
    # Separate incident so an unresolved billing review never gets auto-cleared.
    incident = simulate(selected[1],"E")
    values = [ra.reward(incident["status"]),0,2,0]
    ra.save(target/"incident.json",dict(mode="mock",status=incident["status"],rewards=values,
            group=ra.group(values),review_required=incident["status"] in sft.ERROR))
    return dict(planner=planner,stage=stage,new=new,completed=len(rows),dispatchable=len(selected),
                **result[extraction.FORMAT]["overall"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    for name in ("mock","dry-run","live"):
        modes.add_argument("--"+name,action="store_const",const=name,dest="mode")
    parser.add_argument("--stage",choices=STAGES,default="smoke")
    parser.add_argument("--planner",choices=MODELS,default="r1")
    parser.add_argument("--workers",type=int,choices=range(1,5),default=1)
    parser.add_argument("--samples",type=Path,help="Complete hf.jsonl export for offline dry-run only")
    parser.add_argument("--mock-budget",type=D,default=D("20"))
    parser.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    try:
        if args.audit:
            print(ra.audit())
        print(pilot.encode(run(args.mode or "dry-run",args.stage,args.planner,args.workers,
                               args.mock_budget,args.samples)))
    except (ValueError,OSError,KeyError) as exc:
        parser.error(str(exc))
