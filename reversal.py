"""Day 4E. Descriptive argument-direction checks and offline journal audit."""
from collections import Counter, defaultdict
from dataclasses import replace
from functools import cache
from itertools import permutations
import json

from base_swapper import digest, require
from blocksworld import validate
from extraction import FORMAT, STRICT, compare
from mock_planner import solve
import pilot
from prompts import IDENTITY, render_prompt
import sft

OUT = pilot.RESULTS/"day4e"
DISCOVERY = ("generated_basic/instance-123","generated_basic/instance-395")
CID = "random-v1-4108"
PREFERRED = (("pick-up","c"),("stack","c","a"))


def reverse(goal):
    return frozenset(("on",y,x) for pred,x,y in (f for f in goal if f[0]=="on"))


def reversed_problem(p):
    return replace(p,goal=reverse(p.goal))


@cache
def shortest(p):
    try:
        return len(solve(p))
    except ValueError:
        return None


def analyze(p, status, plan=None):
    rel = frozenset(f for f in p.goal if f[0]=="on")
    rev = reverse(rel)
    original_n = shortest(p)
    rev_n = shortest(reversed_problem(p)) if rev else None
    result = dict(status=status,initial=sorted(p.initial),goal=sorted(p.goal),relational=sorted(rel),
                  other_goals=sorted(p.goal-rel),reversed=sorted(rev),overlap=sorted(rel & rev),
                  discriminating=bool(rev-rel),already=len(rev & p.initial),
                  all_initial=bool(rev) and rev<=p.initial,original_length=original_n,
                  reversed_length=rev_n,reachable=(rev_n is not None if rev else None),
                  original_fraction=None,reversed_fraction=None,newly=None,all_reversed=None,
                  valid=None,original_optimal=None,reversed_optimal=None,plan=plan,
                  label="unparseable" if status=="unparseable_output" else status)
    if status not in {"valid","illegal_action","unsatisfied_goal"}:
        return result
    require(plan is not None,"Missing canonical plan")
    execution = validate(p,[tuple(a) for a in plan])
    require(execution.status==status,"Symbolic replay differs")
    state = execution.states[-1]
    result.update(states=[sorted(s) for s in execution.states], final=sorted(state),
                  unmet=sorted(p.goal-state),index=execution.index,reason=execution.reason)
    if status=="illegal_action":
        return result  # last executable prefix is not a completed plan
    valid = p.goal<=state
    result.update(valid=valid,original_optimal=valid and len(plan)==original_n)
    if not rel:
        result["label"]="reversal_not_applicable"
        return result
    result.update(original_fraction=len(rel & state)/len(rel),reversed_fraction=len(rev & state)/len(rev),
                  newly=len((state-p.initial)&rev),all_reversed=rev<=state,
                  reversed_optimal=rev<=state and len(plan)==rev_n)
    if valid:
        result["label"]="valid_original_goal"
    elif not rev-rel:
        result["label"]="reversal_not_applicable"
    elif rev<=state:
        result["label"]="complete_argument_reversal"
    elif (rev-rel)&state:
        result["label"]="partial_argument_reversal"
    else:
        result["label"]="other_unsatisfied_goal"
    return result


def permutation_matches(p,plan):
    """Nonidentity object relabelings of a failed plan that solve the unchanged problem."""
    matches = []
    for perm in permutations(p.objects):
        names = dict(zip(p.objects,perm))
        alt = [(a,*(names[x] for x in xs)) for a,*xs in plan]
        if validate(p,alt).status=="valid":
            matches.append({k:v for k,v in names.items() if k!=v})
    return matches


def repeats(records,field,distinct_goal=True):
    buckets = defaultdict(list)
    for r in records:
        if r.get(field) and (field=="raw" or r["status"] in ("valid","unsatisfied_goal")):
            buckets[digest(r[field])].append(r)
    groups = []
    for rows in buckets.values():
        if len({r["problem"] for r in rows})<2 or (distinct_goal and len({digest(r["goal"]) for r in rows})<2):
            continue
        groups.append(dict(value=rows[0][field],ids=[r["id"] for r in rows],
                           problems=sorted({r["problem"] for r in rows}),
                           same_initial=len({digest(r["initial"]) for r in rows})==1))
    return groups


def candidates():
    rows = pilot.read_rows(sft.OUT/"real/candidates.jsonl")
    result = {c["candidate_id"]:c["mapping"] for c in rows}
    require(digest(result[CID])=="9af0ed9654087371d22c5d7e152a35006b15766593a1757dc4e17379cef0aa74",
            "Frozen 4108 mapping changed")
    return result | {"original":IDENTITY}


def audit():
    maps = candidates()
    records, excluded, seen = [], [], set()
    counts = defaultdict(Counter)
    for path in sorted(pilot.RESULTS.glob("live*.jsonl")):
        if path.name=="live.sft-4e.jsonl":  # prospective ablations have their own report
            continue
        for i,r in enumerate(pilot.read_rows(path),1):
            try:
                require(r["mode"]=="live" and r["run_id"].startswith("live-"),"Non-live transport")
                uid = r.get("job_id") or r.get("evaluation_id") or f"{r['run_id']}/{r['attempt']}"
                require(uid not in seen,"Duplicate observation")
                p = sft.problem(r["problem"])
                mid = r.get("candidate_id") or r["mapping_id"]
                m = r.get("provenance",{}).get("mapping") or pilot.MAPPINGS.get(r.get("condition")) or maps[mid]
                require(r["request"]["messages"][0]["content"]==render_prompt(p,m),"Changed prompt")
                require(r.get("fingerprint",digest(m))==digest(m),"Changed vocabulary")
                both = compare(r,p,m)
                primary = both[FORMAT]
                info = analyze(p,primary["status"],primary["canonical_plan"])
                if info["status"]=="unsatisfied_goal":
                    info["solving_permutations"]=permutation_matches(p,info["plan"])
                records.append(dict(info,id=uid,run=r["run_id"],attempt=r["attempt"],model=r["model"],
                                    journal=path.name,problem=p.id,candidate=mid,mapping=m,raw=r["raw_answer"],
                                    strict=both[STRICT]["status"],operations=primary["operations"]))
                seen.add(uid)
                counts[path.name][info["status"]]+=1
            except (ValueError,KeyError,TypeError,IndexError,OSError) as exc:
                excluded.append(dict(journal=path.name,line=i,reason=str(exc)))
    errors = [r for r in records if r["status"] in sft.FAIL]
    groups = dict(canonical=repeats(records,"plan"),raw=repeats(records,"raw",False))
    summary = dict(count=len(records),counts=counts,excluded=excluded,errors=errors,repeated=groups,
                   labels=Counter(r["label"] for r in records))
    folder = OUT/"history"
    folder.mkdir(parents=True,exist_ok=True)
    sft.write_lines(folder/"observations.jsonl",records)
    (folder/"audit.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    lines = ["# Historical live journal replay", "", f"{len(records)} unique observations, {len(excluded)} exclusions.",
             "Plan comparisons use legal sequences across different labeled goals. Raw matches include any nonempty answer.",
             f"Repeated canonical sequences across goals {len(groups['canonical'])}. Identical answers across problems {len(groups['raw'])}.",
             "Permutation checks relabel plan arguments globally and re-execute on the unchanged problem. They do not repair results.",
             "", "~~~json",json.dumps(dict(counts=counts,excluded=excluded),indent=2),"~~~"]
    for r in errors:
        lines += ["",f"## {r['candidate']} · {r['problem']} · {r['label']}","", "~~~json",
                  json.dumps({k:v for k,v in r.items() if k not in ("states","mapping","operations")},indent=2),"~~~"]
    (folder/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(len(records),dict(counts),excluded,summary["labels"])
    print({k:len(v) for k,v in groups.items()})
    for r in errors:
        print(r["candidate"],r["problem"],r["label"],r["already"],r["newly"],r["solving_permutations"])
    return summary


if __name__=="__main__":
    audit()
