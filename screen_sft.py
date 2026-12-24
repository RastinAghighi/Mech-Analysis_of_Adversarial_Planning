"""Day 4C. Audit the fixed Day 4A inputs and screen nested matched pairs."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal as D, InvalidOperation, ROUND_CEILING
from itertools import combinations
import json

import attacker
from base_swapper import digest, require
from blocksworld import OBJECTS, RULES, describe, validate
import deepseek
from extraction import extract, FORMAT, STRICT
from mock_planner import solve
import openrouter_r1 as r1
import pilot
from prompts import inverse, render_plan
import sft

EXPERIMENT = "sft-4c"
MANIFEST = "5e4df875c62c04b049c0862ed98d1cd1a5a26f3ca0b551d67c43f138606ca2f5"
CANDIDATES = "0e81189c7589e8af9932a051876314834347f6f0a2aa8884aa7b2695a3bf9a41"
STAGES = {"smoke":10, "pilot":100, "full":500}
SOURCES = ("R-Sw", "B-Sw")


def audit_mapping(mapping):
    attacker.validated(dict(status="valid", mapping=mapping))
    reverse = inverse(mapping)
    require(all(reverse[mapping[k]] == k for k in mapping), "Non-reversible substitution")

    def category(k):
        return "object" if k in OBJECTS else "action" if k in RULES else "predicate"

    pairs = []
    for a,b in combinations(mapping, 2):
        if mapping[a].casefold() == mapping[b].casefold():
            pairs.append(dict(symbols=[a,b], replacements=[mapping[a],mapping[b]],
                              kind=category(a) if category(a)==category(b) else "cross"))
    overlap = {k:v for k,v in mapping.items() if v in mapping}
    folded = {k:v for k,v in mapping.items() if v.casefold() in mapping}
    return dict(case_collision=bool(pairs), collisions=pairs, original_overlap=bool(overlap),
                exact_names=overlap, folded_names=folded)


def audit_job(job, mapping):
    p = sft.problem(job["problem"])
    require(job["request"] == sft.request(job, mapping), "Prompt or route differs from frozen request")
    plan = solve(p)
    expected = validate(p, plan)
    require(len(plan) == job["optimal"] and expected.status == "valid" and p.goal <= expected.states[-1],
            "Reference length or goal mismatch")
    for policy in (STRICT, FORMAT):
        out = extract(p, render_plan(plan, mapping), mapping, policy)
        require(out["status"] == "valid" and out["canonical_plan"] == list(map(list, plan))
                and out["states"] == list(map(describe, expected.states)), f"{policy} trajectory mismatch")


def load(folder=sft.OUT/"real"):
    candidates = pilot.read_rows(folder/"candidates.jsonl")
    jobs = pilot.read_rows(folder/"manifest.jsonl")
    require(len(candidates)==100 and len(jobs)==500, "Incomplete Day 4A inputs")
    flags = {}
    ordered = []
    for i in range(50):
        for source, index in zip(SOURCES, (i, i+50)):
            c = candidates[index]
            cid, mapping = c["candidate_id"], c["mapping"]
            group = jobs[5*index:5*index+5]
            location = "mapping"
            try:
                flags[cid] = audit_mapping(mapping)
                require(c["source"] == source and c["fingerprint"] == digest(mapping), "Source or fingerprint mismatch")
                require(len({j["structural"] for j in group}) == 5, "Repeated structural class")
                for j in group:
                    location = j["problem"]
                    require(j["candidate_id"]==cid and j["fingerprint"]==c["fingerprint"]
                            and j["pool"]=="screen" and j["source"]==source, "Wrong assignment")
                    audit_job(j, mapping)
            except ValueError as exc:
                raise ValueError(f"Blocked {cid} ({location}): {exc}") from exc
            if source == "B-Sw":
                require([j["problem"] for j in group] == [j["problem"] for j in ordered[-5:]], "Unmatched pair")
            ordered.extend(group)
    require(digest(jobs)==MANIFEST and digest(candidates)==CANDIDATES, "Frozen manifest or candidates changed")
    require(sft.N == 5 and str(sft.THRESHOLD) == "3/5" and FORMAT == "format-v1" and STRICT == "strict-v1",
            "Screening policy changed")
    return {c["candidate_id"]:c for c in candidates}, ordered, flags


def forecast(jobs, rows, total, root):
    pending = jobs[len(rows):]
    prices = sft.costs([j["request"] for j in pending], total)
    old = defaultdict(list)
    for row in pilot.read_rows(root/"live.r1-8192.jsonl"):
        if row["mapping_id"].startswith(("random-", "hf-")):
            old["R-Sw" if row["mapping_id"].startswith("random-") else "B-Sw"].append(D(row["ledger_usd"]))
    means = {k:sum(v)/len(v) for k,v in old.items()}
    historical = (sum((means[j["source"]] for j in pending), D(0))
                  if all(j["source"] in means for j in pending) else None)
    screening = sum((D(r["ledger_usd"]) for r in rows), D(0))
    return dict(planned=len(jobs), completed=min(len(rows),len(jobs)), remaining=len(pending),
                previous_experiments=total-screening, screening=screening, spent=total,
                estimated=prices["additional"], conservative=prices["upper_additional"],
                estimated_total=prices["cumulative"], conservative_total=prices["upper_cumulative"],
                minimum_cents=D(prices["upper_cumulative"]).quantize(D(".01"), rounding=ROUND_CEILING),
                historical_n={k:len(v) for k,v in old.items()}, historical_means=means,
                historical_scenario=historical,
                historical_total=total+historical if historical is not None else None)


def check_history(root):
    # A missing journal and its missing summary would otherwise look like zero spend.
    for name,n in (("live",80), ("live.flash-8192",40), ("live.base-swapper-8192",80), ("live.r1-8192",180)):
        require(len(pilot.read_rows(root/f"{name}.jsonl")) >= n, f"Missing historical entries in {name}")


def verify(rows, checkpoint, mode, jobs, run_id, manifest=MANIFEST):
    if checkpoint.exists() or rows:
        require(checkpoint.exists(), "Missing screening summary. Review before resuming.")
        meta = json.loads(checkpoint.read_text(encoding="utf-8"))
        require(meta["run_id"] == run_id and meta["manifest"] == manifest and
                meta["attempts"] == len(rows) and meta["journal_digest"] == digest(rows),
                "Journal or manifest changed. Review before resuming.")
    require(len(rows)<=len(jobs), "Excess records")
    for j,r in zip(jobs,rows):
        require(r["run_id"]==run_id and r["mode"]==mode and r["manifest"]==manifest and
                all(r[k]==j[k] for k in ("job_id","request","candidate_id","source","problem","fingerprint")),
                "Duplicate or conflicting job")
        if not r["review"]:
            require(r["returned_model"] == r1.MODEL and (r["serving_provider"] or "").casefold()==r1.PROVIDER
                    and r["http_status"]==200 and r["reported_usd"] is not None and
                    r["status"] not in sft.ERROR, "Unverified response")


def planner_attempt(job, mapping, transport):
    result = deepseek.attempt(sft.problem(job["problem"]), mapping, job["request"], transport,
                              router_account=r1.account)
    if result["status"] not in sft.ERROR and not result.get("serving_provider"):
        result.update(status="malformed_response", reason="Missing OpenRouter provider")
    return result


def execute(mode, stage, budget, workers, root=pilot.RESULTS, transport=None, inputs=None):
    require(mode in ("mock","live","dry-run") and stage in STAGES and 1<=workers<=4, "Invalid mode, stage or workers")
    require(mode=="mock" or (transport is None and inputs is None and root==pilot.RESULTS),
            "Custom transports or inputs only in mock mode")
    require(mode!="live" or budget is not None, "Live requires explicit cumulative --budget USD")
    require(budget is None or (budget.is_finite() and budget>0), "Invalid budget")
    candidates, full, flags = load() if inputs is None else inputs
    dry = mode=="dry-run"
    mode = "live" if dry else mode
    run_id = mode+"-"+digest([EXPERIMENT, MANIFEST, CANDIDATES, "matched-prefix-v1"])[:16]
    folder = root/"day4c"/mode
    ledger_root = root if mode=="live" else folder
    stem = pilot.stem_for(mode,EXPERIMENT)
    journal = ledger_root/f"{stem}.jsonl"
    checkpoint = ledger_root/f"{stem}-summary.json"
    pending = ledger_root/f"{mode}.pending"
    require(not pending.exists(), f"Unresolved reservations in {pending}. Review before resuming.")
    if mode == "live":
        check_history(root)
    rows, spent, review = pilot.ledger(ledger_root, mode, stem)
    verify(rows,checkpoint,mode,full,run_id)
    jobs = full[:STAGES[stage]]
    prior = len(rows)
    projection = forecast(jobs, rows, spent, root)
    print(mode if not dry else "DRY RUN", run_id, stage, pilot.encode(projection))
    if dry:
        out = root/"day4c"
        out.mkdir(exist_ok=True)
        save(out/"audit.json",flags)
        save(out/f"dry-{stage}.json",dict(projection,run_id=run_id,manifest=MANIFEST,review=review))
        if rows:
            analyze(folder/stage,mode,jobs,candidates,flags,rows[:len(jobs)],review)
        if review:
            print("Review required. Dispatch blocked.")
        return projection
    if mode=="mock" and budget is None:
        budget = D("10")  # Fixed synthetic cap only.
    if not review and prior<len(jobs):
        require(D(projection["conservative_total"])<=budget, "Insufficient cumulative budget for entire stage")
        if mode=="live":
            transport = r1.live_transport()
    folder.mkdir(parents=True, exist_ok=True)

    def reservation(i):
        j = jobs[i]
        return dict(j, mode=mode, run_id=run_id, manifest=MANIFEST, experiment=EXPERIMENT,
                    attempt=i+1, model=r1.MODEL, requested_provider=r1.PROVIDER,
                    serving_provider=None, reported_usd=None, budget_usd=budget,
                    reserved_usd=pilot.maximum(j["request"]))

    def perform(i):
        j = jobs[i]
        mapping = candidates[j["candidate_id"]]["mapping"]
        if mode=="mock" and transport is None:
            pattern = ("IIUVP","IUVVV","TTTTT","UITTX","VXPVV")[(i//10)%5][i%5]
            return sft.simulate(j, mapping, pattern)
        return planner_attempt(j, mapping, transport)

    if not review and prior<len(jobs):
        with pending.open("x",encoding="utf-8") as log:
            require(pilot.ledger(ledger_root,mode,stem)==(rows,spent,review), "Ledger changed. Review required.")
            spent, stop = pilot.dispatch(log,journal,rows,spent,budget,workers,len(jobs),
                                         reservation,perform,True)
            rows = pilot.read_rows(journal)
            with checkpoint.open("w",encoding="utf-8") as f:
                pilot.persist(f,dict(run_id=run_id,manifest=MANIFEST,attempts=len(rows),stop=stop,
                                     journal_digest=digest(rows),ledger_usd=spent))
            verify(rows,checkpoint,mode,full,run_id)
        pending.unlink()
        review = stop=="review required"
    result = analyze(folder/stage,mode,jobs,candidates,flags,rows[:len(jobs)],review)
    print(stage, "new", len(rows)-prior, "completed",result["completed"],"ledger", spent)
    if review:
        incidents = [(r["job_id"],r["reason"],r["returned_model"],r["serving_provider"]) for r in rows if r["review"]]
        raise ValueError(f"Review required. Dispatch blocked. Incidents {incidents}")
    return result


def save(path, data):
    path.write_text(json.dumps(data, default=str, indent=2)+"\n", encoding="utf-8")


def analyze(folder, mode, jobs, candidates, flags, rows, review):
    folder.mkdir(parents=True,exist_ok=True)
    selected = [candidates[j["candidate_id"]] for j in jobs[::5]]
    outcomes = sft.evaluate_rows([dict(j,mode=mode) for j in jobs],candidates.values(),rows,mode)
    sft.write_lines(folder/"outcomes.jsonl",outcomes)
    policies, exported = sft.report(selected,outcomes,mode,folder,export=not review)
    scores = pilot.read_rows(folder/"scores.jsonl")
    for score in scores:
        score.update(flags[score["candidate_id"]])
    sft.write_lines(folder/"scores.jsonl",scores)
    title = "Synthetic only" if mode=="mock" else "Recorded screening"
    lines = [f"# {title}", "", f"{len(rows)} of {len(jobs)} recorded. {exported} examples exported. Review required {review}.",
             "Costs use the screening ledger in USD. Missing and technical outcomes block eligibility.",
             "Confirmed and valid rates use scheduled jobs. Conditional rates use evaluable plans.",
             "Observed non-success uses substantive outputs. Breakdown comparisons are descriptive only."]
    for policy, sources in policies.items():
        lines += ["",f"## {policy}","","|Source|Evaluated|Complete|Qualified|Below|Unresolved|Incomplete|USD|USD/evaluated|USD/qualified|",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        rates = []
        for source,data in sources.items():
            cost = sum((D(r["ledger_usd"]) for r in rows if r["source"]==source),D(0))
            d, pooled = data["decisions"], data["pooled"]
            data.update(usd=cost, per_evaluated=sft.rate(cost,data["evaluated"]),
                        per_qualified=sft.rate(cost,d["qualified"]))
            for key in ("valid","truncated","unparseable_output"):
                pooled[key+"_rate"] = pooled["counts"][key]/pooled["scheduled"]
            values = [source,data["evaluated"],data["complete"],d["qualified"],d["definitely_below"],
                      d["unresolved"],d["incomplete"],cost,data["per_evaluated"],data["per_qualified"]]
            lines.append("|"+"|".join("NA" if v is None else str(v) for v in values)+"|")
            values = [pooled[k] for k in ("lower","upper","conditional","non_success","valid_rate",
                                          "truncated_rate","unparseable_output_rate")]
            rates.append("|"+source+"|"+"|".join("NA" if v is None else f"{v:.1%}" for v in values)+"|")
        lines += ["","|Source|Confirmed|Upper|Conditional|Non-success|Valid|Truncated|Unparseable|",
                  "|---|---|---|---|---|---|---|---|",*rates]
    breakdown = defaultdict(lambda:defaultdict(Counter))
    paired = []
    for i,j in enumerate(jobs):
        diag = flags[j["candidate_id"]]
        status = outcomes[i][FORMAT]["status"] if i<len(rows) else "missing"
        for feature in ("blocks","optimal","case_collision","original_overlap"):
            value = j[feature] if feature in j else diag[feature]
            breakdown[j["source"]][f"{feature}={value}"][status] += 1
        if j["source"]=="B-Sw" and i<len(rows):
            paired.append(dict(problem=j["problem"],random_id=jobs[i-5]["candidate_id"],base_id=j["candidate_id"],
                               random=outcomes[i-5][FORMAT]["status"],base=status))
    pairs = Counter((p["random"],p["base"]) for p in paired)
    table = [dict(random=a,base=b,count=n) for (a,b),n in sorted(pairs.items())]
    lines += ["","## Matched outcomes under format-v1","","|Random|Base|Pairs|","|---|---|---|"]
    lines += [f"|{a}|{b}|{n}|" for (a,b),n in sorted(pairs.items())]
    lines += ["","## Descriptive counts under format-v1","","|Source|Group|Scheduled|Failures|Valid|Truncated|Unparseable|Other or missing|",
              "|---|---|---|---|---|---|---|---|"]
    for source,groups in breakdown.items():
        for label,c in groups.items():
            fail = sum(c[k] for k in sft.FAIL)
            other = sum(c.values())-fail-c["valid"]-c["truncated"]-c["unparseable_output"]
            lines.append(f"|{source}|{label}|{sum(c.values())}|{fail}|{c['valid']}|{c['truncated']}|{c['unparseable_output']}|{other}|")
    result = dict(mode=mode,manifest=MANIFEST,planned=len(jobs),completed=len(rows),exported=exported,
                  review=review,policies=policies,format_breakdown=breakdown,format_pairs=table)
    save(folder/"summary.json",result)
    sft.write_lines(folder/"pairs.jsonl",paired)
    (folder/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    for name in ("dry-run","mock","live"):
        group.add_argument("--"+name,action="store_const",const=name,dest="mode")
    parser.add_argument("--stage",choices=STAGES,default="smoke")
    parser.add_argument("--budget",help="Cumulative USD ceiling, mandatory for live")
    parser.add_argument("--workers","--concurrency",type=int,choices=range(1,5),default=1)
    args = parser.parse_args()
    try:
        execute(args.mode or "dry-run",args.stage,D(args.budget) if args.budget is not None else None,args.workers)
    except (ValueError,InvalidOperation,KeyError,OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
