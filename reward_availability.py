"""Day 5E. Frozen Day 5D-B cohort. Live requires pinned evidence and stage approval."""
import argparse
from decimal import Decimal as D, ROUND_CEILING
from hashlib import sha256
import json
import re
from threading import Lock

import day5d as d
from day5d import rc, rp, v, require, digest
from reward_pilot import pilot, ra, r1, sft, extraction
from prompts import IDENTITY, inverse, render_prompt
import availability_report as report
import reward_incident as incident

OUT = d.OUT.parent/"day5e"
ARCHIVE = "2cf473e0950b71aae1021c3ba3212aa2b1c827787bef9c9c1bff0f16870e261a"
PROJECT = "4908a80a8190c922edf0b7059b88242f0a9886b3dc91c5529f52d6ad7ae323ee"
EXPERIMENT = "reward-5e"
BASE = D("8.398060472")
STAGES = dict(smoke=5,pilot=25,full=95)
PIN = "c14cf5cd5663d8a1ca7b8b6efc67f4b2574fbbf71fefd58b4aa0f195041ccf0c"
EVIDENCE = OUT.parent/"day5e1/provider/metadata.json"
EVIDENCE_PIN = "3f806a0b22e902072d7ff5fa3a18abf6c163eb8ee307c9230d9bccf67bd4f2f3"


def cohort():
    path = d.OUT/"day5d_samples.zip"
    source,history = d.history()
    designs = d.designs(source)
    require(sha256(path.read_bytes()).hexdigest()==ARCHIVE and d.bundle(source)[1]==PROJECT
            and sha256((d.OUT/"day5d_project.zip").read_bytes()).hexdigest()==PROJECT
            and json.loads((d.OUT/"manifest.json").read_bytes())==designs, "Wrong Day 5D inputs")
    records = d.ds.load(path,designs,PROJECT,v.extract)
    for name,rows in {**history,**records}.items():
        for x in rows:
            x["primary"] = v.extract(x["raw"],x["truncated"])["B"]
        valid = [bool(x["primary"]) for x in rows]
        require((sum(valid),sum(all(valid[i:i+4]) for i in range(0,80,4)))==
                {"B":(14,0),"C":(27,1),"D-A":(53,4),"D-B":(79,19)}[name],"Changed historical validity")
    a,b = records.values()
    require(sum("missing e" in x["validation"]["reasons"] for x in a)==14
            and not any(x["truncated"] for x in a+b)
            and [sum(len(x[k]) for x in b) for k in ("actions","forced","generated_ids")]==[3837,3521,7358]
            and len({digest(x["primary"]) for x in b if x["primary"]})==79
            and [(x["candidate_id"],x["validation"]["reasons"]) for x in b if not x["primary"]]
            ==[("g03-1",["duplicate value 'K'"])],"Day 5D reference mismatch")
    for old,u,w in zip(history["C"],a,b):
        lines = old["prompt"].splitlines(True)
        require(w["input_ids"]==old["input_ids"] and w["prompt"]==old["prompt"]
                and u["prompt"]=="".join(s for s in lines if not s.startswith("Objects in this problem: "))
                and u["info"]==w["info"]==old["info"]
                and all(old[k]==u[k]==w[k] for k in ("seed","problem","group","sample","policy","candidate_id")),
                "Changed historical trajectory")
    eligible = [r for i in range(0,80,4) if all(x["primary"] for x in b[i:i+4]) for r in b[i:i+4]]
    require(len(eligible)==76 and all(x["group"]!="g03" for x in eligible),"Selection mismatch")
    # Restore checksum-covered records. Only the separate job view carries policy B.
    view = [dict(x,validation=dict(mapping=x["primary"])) for x in eligible]
    for x in eligible:
        del x["primary"]
        require(digest({k:u for k,u in x.items() if k!="checksum"})==x["checksum"],"Trajectory drift")
    return source,view,{x["candidate_id"]:x for x in eligible}


def freeze():
    source,view,records = cohort()
    # jobs() checks reverse translation and full symbolic state sequences under both policies.
    jobs = rp.jobs("r1",view)
    groups = {g["id"]:g for g in source["groups"]}
    for j in jobs:
        p,m = sft.problem(j["problem"]),j["mapping"]
        g = groups[j["group"]]
        rev = inverse(m)
        require(g["problem"]==p.id and {k:rev[m[k]] for k in IDENTITY}==IDENTITY,"Non-reversible")
        prompt = render_prompt(p,m)
        # Substitution on symbol slots only. English instructions never undergo string replacement.
        tags = {k:f"tag{i}end" for i,k in enumerate(IDENTITY)}
        check = render_prompt(p,tags)
        require(re.sub(r"tag\d+end",lambda t:m[inverse(tags)[t[0]]],check)==prompt
                and j["request"]==r1.payload(prompt,32768,reward=True),"Renderer drift")
        x = records.get(j["candidate_id"])
        j.update(blocks=g["blocks"],optimal=g["optimal"],mapping_sha256=digest(m),
                 prompt_sha256=sha256(prompt.encode()).hexdigest(),trajectory=x["checksum"] if x else None)
        j.pop("job_id")
        j["job_id"] = digest([EXPERIMENT,j])
    require(len(jobs)==len({j["job_id"] for j in jobs})==95 and len({j["problem"] for j in jobs})==19
            and [j["sample"] for j in jobs]==list(range(5))*19,"Bad job manifest")
    manifest = dict(version="day5e-v1",archive=ARCHIVE,project=PROJECT,stages=STAGES,
                    excluded=["g03-"+str(i) for i in range(1,5)],mapping_policy=d.c.PRIMARY,
                    primary=extraction.FORMAT,sensitivity=extraction.STRICT,epsilon=ra.EPS,
                    min_resolved=15,min_controls=15,green=5,positive=2,jobs=jobs)
    require(digest(manifest)==PIN,"Design changed")
    return manifest,records


def historical():
    rows = [r for _,r in ra.past()]
    ids = {r["completion_id"] for r in rows}
    require(len(rows)==len(ids)==704 and sum(D(r["ledger_usd"]) for r in rows)==BASE,"Ledger mismatch")
    sample = [r for r in rows if r["model"]==r1.MODEL and r["request"]["max_tokens"]==16384]
    require(len(sample)==174 and sum(r["finish_reason"]=="length" for r in sample)==11,"Cohort mismatch")
    # Censored records continued to the new cap for this scenario. Not observed lengths.
    mean = D(sum(32768 if r["finish_reason"]=="length" else r["usage"]["completion_tokens"]
                 for r in sample))/len(sample)
    return ids,mean


def projection(jobs,done,spent,mean):
    todo = jobs[done:]
    sizes = [pilot.bounds(j["request"]) for j in todo]
    inputs = sum(i for i,_ in sizes)
    bound = sum(b for _,b in sizes)
    n = len(todo)
    maximum = sum((pilot.maximum(j["request"]) for j in todo),D(0))
    require(maximum==r1.cost(bound,n*32768),"Reservation drift")
    total = spent+maximum
    def cents(x):
        return x.quantize(D(".01"),rounding=ROUND_CEILING)
    return dict(scheduled=len(jobs),completed=min(done,len(jobs)),remaining=n,inputs=inputs,upper_inputs=bound,
                nominal_tokens=n*1024,historical_tokens=n*mean,upper_tokens=n*32768,
                nominal=r1.cost(inputs,n*1024),historical=r1.cost(inputs,n*mean),upper=maximum,
                existing=spent,maximum_total=total,minimum_budget=cents(total),
                recommended=cents(total+maximum*D(".05")))


def response_verified(r):
    u = r["usage"]
    return (r["http_status"]==200 and r.get("returned_model")==r1.MODEL
            and (r.get("serving_provider") or "").lower()==r1.PROVIDER
            and isinstance(r.get("completion_id"),str) and bool(r["completion_id"].strip())
            and r["status"] in sft.FAIL|sft.OTHER|{"valid"}
            and r["finish_reason"] in ({"length"} if r["status"]=="truncated" else
                {"refusal","content_filter","stop"} if r["status"]=="refused" else {"stop"})
            and type(u["completion_tokens"])==type(u["prompt_tokens"])==int
            and 0<=u["completion_tokens"]<=32768 and 0<u["prompt_tokens"]<=pilot.bounds(r["request"])[1]
            and type(u["total_tokens"]) is int and u["total_tokens"]==u["prompt_tokens"]+u["completion_tokens"]
            and r.get("reported_usd") is not None)


def verified(r):
    u = r["usage"]
    return (response_verified(r) and r.get("cost_usd") is not None
            and (u["reasoning_tokens"] is None or type(u["reasoning_tokens"]) is int
                 and 0<=u["reasoning_tokens"]<=u["completion_tokens"]))


def verify_evidence():
    require(EVIDENCE.is_file(),"Missing route evidence")
    metadata = json.loads(EVIDENCE.read_bytes())
    require(digest(metadata)==EVIDENCE_PIN,"Changed provider evidence")
    r1.check_metadata(metadata)


def reviewed_transport(jobs,approval=None,timeout=r1.REWARD_TIMEOUT):
    stage = next((name for name,n in STAGES.items() if n==len(jobs)),None)
    require(stage and approval=="live-"+PIN[:16]+"/"+stage,"Live blocked without stage approval")
    verify_evidence()
    frozen = json.loads((OUT/"manifest.json").read_bytes())
    require(digest(frozen)==PIN and jobs==frozen["jobs"][:len(jobs)],"Changed jobs")
    for j in jobs:
        body = j["request"]
        require(r1.payload(body["messages"][0]["content"],32768,reward=True)==body,"Unreviewed payload")
    return r1.live_transport(reward=True,timeout=timeout)


def reviewed_answer(r):
    """Only fully recorded responses with independently checkable charges can be settled here."""
    u = r["usage"]
    reserve = pilot.maximum(r["request"])
    require(r["status"]=="malformed_response" and r.get("accounting_anomaly")=="reasoning_exceeds_completion"
            and r.get("reason")=="Unverified response. reasoning_exceeds_completion"
            and r["cost_usd"] is None and r["finish_reason"]=="stop"
            and isinstance(r["raw_answer"],str) and r["raw_answer"].strip()
            and type(u["reasoning_tokens"]) is int and type(u["completion_tokens"]) is int
            and type(u["prompt_tokens"]) is int and u["reasoning_tokens"]>u["completion_tokens"]
            and r.get("reported_usd") is not None
            and D(r["ledger_usd"])==D(r["reserved_usd"])==reserve
            and 0<=D(r["reported_usd"])<=r1.cost(u["prompt_tokens"],u["completion_tokens"])<=reserve,
            "Unsupported review at attempt "+str(r["attempt"]))
    answer = dict(r,status=r["answer_status"],reason=r["answer_reason"])
    require(response_verified(answer) and r["model"]==r1.MODEL and r["requested_provider"]==r1.PROVIDER,
            "Additional integrity failure at attempt "+str(r["attempt"]))
    return ra.replay(answer,r["mapping"])


def counter_only(r):
    """After identity/duplicate checks. Never use scientific success as an eligibility gate."""
    u = r["usage"]
    if not (r.get("accounting_anomaly")=="reasoning_exceeds_completion"
            and r.get("answer_status") in rp.deepseek.PLANS | {"unparseable_output"}
            and r["status"]==r["answer_status"] and r["reason"]==r["answer_reason"]
            and r["finish_reason"]=="stop" and isinstance(r["raw_answer"],str) and r["raw_answer"].strip()
            and response_verified(r) and r["completion_id"]==r["completion_id"].strip()
            and type(u["reasoning_tokens"]) is int and u["reasoning_tokens"]>u["completion_tokens"]>0):
        return False
    p,c = u["prompt_tokens"],u["completion_tokens"]
    price = r1.cost(p,c)
    details = r.get("cost_details",{})
    expected = dict(upstream_inference_cost=price,upstream_inference_prompt_cost=r1.cost(p,0),
                    upstream_inference_completions_cost=r1.cost(0,c))
    return (D(r["reported_usd"])==price<=pilot.maximum(r["request"])
            and all(D(str(details[k]))==v for k,v in expected.items() if k in details))


def check_adjudication(r):
    outcomes = reviewed_answer(r)
    require(counter_only(dict(r,status=r["answer_status"],reason=r["answer_reason"]))
            and outcomes[extraction.STRICT]["status"]=="unparseable_output"
            and outcomes[extraction.FORMAT]["status"]=="valid" and ra.reward("valid")==0,
            "Attempt 19 adjudication did not reproduce")


def verify(rows,path,mode,manifest,seen,*,preparing=False,receipt_pin=None,proposal=False):
    run = mode+"-"+digest(manifest)[:16]
    if rows or path.exists():
        require(path.exists(),"Missing checkpoint")
        meta = json.loads(path.read_bytes())
        require(meta["run_id"]==run and meta["attempts"]==len(rows) and meta["journal_digest"]==digest(rows)
                and meta["manifest"]==PIN and D(meta["ledger_usd"])==BASE+sum(D(r["ledger_usd"]) for r in rows),
                "Journal or ledger changed")
    require(len(rows)<=95 and sorted(r["completion_order"] for r in rows)==list(range(1,len(rows)+1)),
            "Incomplete journal")
    evidence = None
    previous = 0
    if mode=="live" and (preparing or (path.parent/"day5e4").exists() or any(r["review"] for r in rows)):
        evidence = incident.check(path.parent,rows,manifest,preparing)
        previous,parent,accepted = incident.chain(path.parent,rows,evidence,receipt_pin,publishing=proposal)
        if accepted:
            check_adjudication(rows[18])
            evidence = dict(evidence,adjudicated=19)
    require(evidence or not (proposal or receipt_pin),"Missing historical reconciliation")
    seen = set(seen)
    new = []
    for i,(r,j) in enumerate(zip(rows,manifest["jobs"]),1):
        require(r["run_id"]==run and r["manifest"]==PIN and r["attempt"]==i and r["mode"]==mode
                and r["experiment"]==EXPERIMENT and all(r[k]==v for k,v in j.items())
                and r["completion_id"] not in seen,f"Identity mismatch or duplicate completion at attempt {i}")
        seen.add(r["completion_id"])
        if evidence and i in incident.AFFECTED:
            # audit() authenticated the original bytes, charges and missing answers.
            continue
        if "accounting_policy" in r:
            require(evidence and evidence.get("adjudicated")==19 and i>24 and not r["review"]
                    and r["accounting_policy"]==r1.COUNTER_POLICY and counter_only(r)
                    and r["model"]==r1.MODEL and r["requested_provider"]==r1.PROVIDER
                    and D(r["cost_usd"]["estimated"])==D(r["reported_usd"])
                    and D(r["ledger_usd"])==D(r["reserved_usd"])==pilot.maximum(j["request"]),
                    f"Invalid counter exception at attempt {i}")
            ra.replay(r,j["mapping"])
            continue
        if r["review"] and evidence:
            if i>previous:
                new.append(f"{i} {r['candidate_id']}: {r.get('accounting_anomaly') or r['status']} ({r['reason']})")
                if not proposal:
                    continue
            reviewed_answer(r)
            continue
        require(not r["review"] and verified(r) and not r.get("accounting_anomaly"),
                f"Review required at attempt {i}")
        reserve = pilot.maximum(j["request"])
        u = r["usage"]
        amount = r1.cost(u["prompt_tokens"],u["completion_tokens"])
        require(D(r["reserved_usd"])==reserve and D(r["cost_usd"]["estimated"])==amount
                and 0<=D(r["reported_usd"])<=amount==D(r["ledger_usd"])<=reserve,"Charge mismatch")
        replay = ra.replay(r,j["mapping"])
        if evidence and i==14:
            outcome = replay[extraction.FORMAT]
            require(outcome["status"]=="illegal_action" and outcome["index"]==9
                    and ra.reward(outcome["status"])==2,"Incident reward changed")
    if proposal:
        return incident.settlement(path.parent,rows,previous,parent,path.read_bytes(),path.parent/incident.PENDING)
    if new:
        marker = path.parent/incident.PENDING
        if marker.exists():
            incident.settled_window(pilot.read_rows(marker),rows,previous)
        raise ValueError("Unresolved new review: "+", ".join(new))
    return evidence


def review_proposal(root,receipt_pin=None):
    """Read-only. The proposal is not an approval or a live dispatch permit."""
    manifest,_ = freeze()
    seen,_ = historical()
    rows,paid,review = pilot.ledger(root,"live","live.reward-5e")
    require(review and paid==BASE+sum(D(r["ledger_usd"]) for r in rows),"Unexpected ledger")
    return verify(rows,root/incident.CHECKPOINT,"live",manifest,seen,receipt_pin=receipt_pin,proposal=True)


def settle_review(root,*,approved_sha256,receipt_pin=None,adjudicate=False):
    """Explicit offline approval only. No transport or observation edits."""
    def proposal():
        data = review_proposal(root,receipt_pin)
        if adjudicate:
            data = incident.adjudicated(data)
            check_adjudication(pilot.read_rows(root/incident.JOURNAL)[18])
        return data
    data = proposal()
    require(incident.fingerprint(data)==approved_sha256,"Unapproved settlement")
    folder = root/"day5e4"/"settlements"
    folder.mkdir(exist_ok=True)
    path = folder/f"{data['attempts']:03}.json"
    incident.publish(path,data)
    require(proposal()==data and path.read_bytes()==incident.receipt(data)
            and not path.with_suffix(".pending").exists(),"Changed incident during settlement")
    (root/incident.PENDING).rename(path.with_suffix(".pending"))
    return data


def recover_second(root,approved_sha256):
    """Idempotent Day 5E.6 operation. Never touch another dispatch window."""
    path = root/"day5e4/settlements/024.json"
    if not path.with_suffix(".pending").exists():
        settle_review(root,approved_sha256=approved_sha256,adjudicate=True)
    manifest,_ = freeze()
    seen,_ = historical()
    rows,paid,review = pilot.ledger(root,"live","live.reward-5e")
    require(review and len(rows)==24 and paid==D("9.009141872") and not (root/incident.PENDING).exists(),
            "Wrong second recovery state")
    evidence = verify(rows,root/incident.CHECKPOINT,"live",manifest,seen,receipt_pin=approved_sha256)
    require(evidence.get("adjudicated")==19,"Missing adjudication")
    return json.loads(path.read_bytes())


def reconcile(root=pilot.RESULTS):
    """Offline only. Retire precisely the pinned 16-attempt incident once."""
    manifest,records = freeze()
    seen,_ = historical()
    rows,paid,review = pilot.ledger(root,"live","live.reward-5e")
    require(review and paid==BASE+sum(D(r["ledger_usd"]) for r in rows),"Unexpected ledger")
    pending = (root/incident.PENDING).exists()
    checkpoint = root/incident.CHECKPOINT
    evidence = verify(rows,checkpoint,"live",manifest,seen,preparing=pending)
    require(evidence is not None,"No incident")
    group = report.summarize(rows[10:15],records,extraction.FORMAT)[2][0]
    require(group["group"]=="g04" and group["composition"]=="incomplete"
            and group["advantages"] is None and [group[f"candidate_{i}"] for i in range(1,5)]
            ==evidence["g04"]["rewards"],"Changed scientific disposition")
    if pending:
        incident.retire(root,evidence)
        require(verify(rows,checkpoint,"live",manifest,seen)==evidence,"Recovery verification failed")
    return evidence


def execute(mode,stage,budget=None,workers=1,approval=None,root=pilot.RESULTS,fixture=None,timeout=r1.REWARD_TIMEOUT,
            receipt_pin=None):
    require(type(timeout) is int and 1<=timeout<=3600,"Invalid socket timeout")
    require(mode in ("mock","dry-run","live") and stage in STAGES and 1<=workers<=(1 if stage=="smoke" else 4),
            "Invalid mode, stage or worker count")
    require(mode=="mock" or (root==pilot.RESULTS and fixture is None),"Only mock accepts fixtures")
    manifest,records = freeze()
    require(digest(manifest)==PIN,"Wrong frozen manifest")
    out = root/"day5e"
    frozen = out/"manifest.json"
    dry = mode=="dry-run"
    mode = "live" if dry else mode
    run = mode+"-"+PIN[:16]
    folder = out/mode
    ledger = root if mode=="live" else folder
    stem = pilot.stem_for(mode,EXPERIMENT)
    pending = ledger/(mode+".pending")
    journal = ledger/(stem+".jsonl")
    checkpoint = ledger/(stem+"-summary.json")
    seen,mean = historical()
    rows,paid,review = pilot.ledger(ledger,mode,stem)
    spent = paid if mode=="live" else BASE+paid
    evidence = verify(rows,checkpoint,mode,manifest,seen,receipt_pin=receipt_pin)
    policy = bool(evidence and evidence.get("adjudicated")==19)
    require(not pending.exists(),"Unsettled reservations. Manual reconciliation required")
    require(review==(evidence is not None) and spent==BASE+sum(D(r["ledger_usd"]) for r in rows),
            "Ledger review required")
    prior = len(rows)
    require(all(not (folder/k/"summary.json").exists() or prior>=n for k,n in STAGES.items()),
            "Ledger shorter than prior stage")
    jobs = manifest["jobs"][:STAGES[stage]]
    previous = {5:0,25:5,95:25}[len(jobs)]
    if prior or checkpoint.exists() or (mode=="live" and not dry):
        require(frozen.exists(),"Missing frozen manifest")
    v.save_json(frozen,manifest)
    cost = projection(jobs,prior,spent,mean)
    if dry:
        prior_max = projection(jobs[:previous],0,BASE,mean)["maximum_total"]
        data = dict(run_id=run,manifest=PIN,stage=stage,live_ready=False,remaining=cost,
                    cumulative=projection(jobs,0,BASE,mean),
                    incremental_after_max_predecessor=projection(jobs,previous,prior_max,mean),
                    currency="USD",history="174 R1 at 16384. 11 censored extended to 32768. Provisional rates.",
                    margin="5% of remaining upper cost")
        # Historical forecasts are immutable. Record a separate provider review.
        verify_evidence()
        data.update(provider_review="GREEN public metadata only",evidence=EVIDENCE_PIN,
                    live_ready=False,authorization="pending",socket_timeout=timeout,
                    outstanding_reservations=0,authorized_budget=None)
        if policy:
            data.update(accounting_policy=r1.COUNTER_POLICY,receipt_pin=receipt_pin)
        v.save_json(out.parent/"day5e1"/f"dry-{stage}-{prior}-{timeout}.json",data)
        return data
    require(prior>=previous,"Complete and verify preceding stage first")
    if mode=="live":
        require(approval==run+"/"+stage and budget is not None,"Explicit stage approval and budget required")
    if budget is None:
        budget = D("20")  # mock only
    require(budget.is_finite() and budget>=cost["maximum_total"],"Insufficient cumulative stage budget")
    folder.mkdir(parents=True,exist_ok=True)
    if prior<len(jobs):
        claimed = seen | {r["completion_id"] for r in rows}
        lock = Lock()
        if mode=="live":
            transport = reviewed_transport(jobs,approval,timeout)
        def reserve(i):
            j = jobs[i]
            return dict(j,attempt=i+1,mode=mode,experiment=EXPERIMENT,manifest=PIN,run_id=run,
                        model=r1.MODEL,requested_provider=r1.PROVIDER,serving_provider=None,reported_usd=None,
                        budget_usd=budget,reserved_usd=pilot.maximum(j["request"]))
        def perform(i):
            j = jobs[i]
            if mode=="mock":
                patterns = ("VVIVU","VVVVV","VIUIU","VIVVV","VIUIV","VVTVV","IVPVU","TVXVV")
                result = fixture(j) if fixture else rp.simulate(j,patterns[i//5%len(patterns)][i%5])
                result["latency_s"] = 0
            else:
                result = rp.deepseek.attempt(sft.problem(j["problem"]),j["mapping"],j["request"],
                                             transport,router_account=r1.account)
            with lock:
                duplicate = result.get("completion_id") in claimed
                claimed.add(result.get("completion_id"))
            if (policy and i>=24 and not duplicate and result["status"]=="malformed_response"
                    and result["reason"]=="reasoning_exceeds_completion" and result.get("answer_status")
                    and result["cost_usd"] is None):
                answer = dict(result,status=result["answer_status"],reason=result["answer_reason"])
                if counter_only(dict(answer,request=j["request"])):
                    return dict(answer,accounting_policy=r1.COUNTER_POLICY,
                                cost_usd={"estimated":answer["reported_usd"]})
            if not verified(dict(result,request=j["request"])) or duplicate:
                result.update(status="malformed_response" if result["status"] not in sft.ERROR else result["status"],
                              cost_usd=None,reason="Unverified response. "+result["reason"])
            return result
        with pending.open("x",encoding="utf8") as log:
            require(pilot.ledger(ledger,mode,stem)==(rows,paid,review),"Concurrent ledger change")
            if evidence:
                require(verify(rows,checkpoint,mode,manifest,seen,receipt_pin=receipt_pin)==evidence,"Incident evidence changed")
            spent,stop = pilot.dispatch(log,journal,rows,spent,budget,workers,len(jobs),reserve,perform,True)
            rows = pilot.read_rows(journal)
            with checkpoint.open("w",encoding="utf8") as f:
                pilot.persist(f,dict(run_id=run,attempts=len(rows),manifest=PIN,journal_digest=digest(rows),
                                     ledger_usd=spent,stop=stop))
            verify(rows,checkpoint,mode,manifest,seen,receipt_pin=receipt_pin)
        pending.unlink()
    require(len(rows)>=len(jobs),"Stage incomplete")
    selected = rows[:len(jobs)]
    result = report.save(folder/stage,selected,records,mode,stage,BASE,adjudicated=policy and len(selected)>=19)
    return dict(run=run,new=len(rows)-prior,completed=len(selected),spent=spent,groups=result["counts"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    for name in ("dry-run","mock","live"):
        choice.add_argument("--"+name,dest="mode",action="store_const",const=name)
    parser.add_argument("--stage",choices=STAGES,required=True)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--budget",type=D)
    parser.add_argument("--approval")
    parser.add_argument("--receipt-pin",help="Independently approved SHA-256 of the latest additional settlement")
    parser.add_argument("--timeout",type=int,default=r1.REWARD_TIMEOUT,help="Socket inactivity seconds (1-3600)")
    print(pilot.encode(execute(**vars(parser.parse_args()))))
