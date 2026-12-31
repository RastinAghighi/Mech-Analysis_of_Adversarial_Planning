"""Day 5E derived diagnostics. No dispatch or policy updates."""
from collections import Counter, defaultdict
import csv
from decimal import Decimal as D
from io import StringIO
from prompts import IDENTITY
import random
from statistics import mean

from reward_pilot import ra, sft, extraction, pilot, r1
from reward_validity import write, save_json
from reward_candidates import digest, require

LABELS = ["all_zero","one_positive","two_positive","three_positive","all_positive","incomplete"]


def group(values):
    a = ra.group(values)["advantages"]
    adv = a["standardized"] if a else None
    return dict(composition=LABELS[values.count(2)] if a else "incomplete",
                informative=bool(a and a["signal"]),possible=not a or a["signal"],
                mean=a["mean"] if a else None,sd=a["sd"] if a else None,advantages=adv,
                positive=sum(x>0 for x in adv) if a else None,negative=sum(x<0 for x in adv) if a else None,
                zero=sum(x==0 for x in adv) if a else None)


def attribution(control,reward):
    if None in (control,reward):
        return "E"
    return {(0,2):"A",(0,0):"B",(2,2):"C",(2,0):"D"}[control,reward]


def decision(n,resolved,signal,controls):
    if n!=19:
        return dict(guideline="interim",weak_controls=None)
    return dict(guideline="insufficiently resolved" if resolved<15 else
                "green" if signal>=5 else "yellow" if signal else "red",weak_controls=controls<15)


def frequency(count,total):
    return dict(count=count,denominator=total,rate=ra.ratio(count,total))


def outcomes(rows):
    statuses = Counter(x["status"] for x in rows)
    n = len(rows)
    valid = statuses["valid"]
    positive = sum(statuses[k] for k in sft.FAIL)
    unknown = n-valid-positive
    return dict(n=n,statuses=dict(statuses),observed_success=frequency(valid,n),
                conditional_accuracy=frequency(valid,valid+positive),confirmed=frequency(positive,n),
                illegal=frequency(statuses["illegal_action"],n),unmet=frequency(statuses["unsatisfied_goal"],n),
                truncated=frequency(statuses["truncated"],n),format_failure=frequency(statuses["unparseable_output"],n),
                infrastructure=frequency(sum(statuses[k] for k in sft.ERROR),n),unresolved=frequency(unknown,n),
                positive_bounds=[positive/n,(positive+unknown)/n])


def bootstrap(groups):
    # Each resampled unit includes the control and all four attacked outcomes.
    vectors = [(int(g["informative"]),g["failures"]/4,g["valid"]/4-int(g["control"]=="valid")) for g in groups]
    rng = random.Random(42)
    draws = [list(map(mean,zip(*rng.choices(vectors,k=len(groups))))) for _ in range(5000)]
    return {key:dict(estimate=mean(col),interval95=[sorted(draw)[124],sorted(draw)[4874]])
            for key,col,draw in zip(("informative","confirmed","success_attacked_minus_control"),
                                    zip(*vectors),zip(*draws))}


def summarize(rows,records,policy):
    observations,groups,links = [],[],[]
    for i in range(0,len(rows),5):
        five = rows[i:i+5]
        outcomes5 = []
        for r in five:
            result = ra.replay(r,r["mapping"])[policy]
            reward = ra.reward(result["status"])
            j = result["index"]
            obs = dict(group=r["group"],candidate=r["candidate_id"],problem=r["problem"],sample=r["sample"],
                blocks=r["blocks"],optimal=r["optimal"],job_id=r["job_id"],completion_id=r["completion_id"],
                status=result["status"],reward=reward if r["sample"] else None,reason=result["reason"],
                illegal_index=j,illegal_action=result["canonical_plan"][j-1] if result["status"]=="illegal_action" else None,
                completion_tokens=r["usage"]["completion_tokens"],latency=r["latency_s"],ledger=r["ledger_usd"],
                reported=r["reported_usd"],matched=None)
            if r["sample"]:
                t = records[r["candidate_id"]]
                require(r["trajectory"]==t["checksum"] and digest(r["mapping"])==r["mapping_sha256"],
                        "Trajectory mismatch")
                obs.update(matched=attribution(outcomes5[0],reward),tokens=len(t["generated_ids"]),
                           decisions=len(t["actions"]),case_collision=bool(t["validation"]["case_collisions"]))
                names = [r["mapping"][k] for k in IDENTITY]
                obs["digits"] = any(ch.isdigit() for s in names for ch in s)
                obs["punctuation"] = any("-" in s or "_" in s for s in names)
                for key,subset in [("identifier",names),("action",names[:4]),("predicate",names[4:9]),("object",names[9:])]:
                    obs[key] = round(mean(map(len,subset)),2)
            outcomes5.append(reward)
            observations.append(obs)
        control,*values = outcomes5
        stats = group(values)
        g = dict(group=r["group"],problem=r["problem"],blocks=r["blocks"],optimal=r["optimal"],
                 control=observations[-5]["status"],control_valid=None if control is None else control==0,
                 control_tokens=observations[-5]["completion_tokens"],valid=values.count(0),failures=values.count(2),
                 unresolved=values.count(None),decisions=sum(o["decisions"] for o in observations[-4:]),
                 **{f"candidate_{j}":v for j,v in enumerate(values,1)},**stats)
        groups.append(g)
        for j,r in enumerate(five[1:]):
            t = records[r["candidate_id"]]
            links.append(dict(mode=r["mode"],run=r["run_id"],job_id=r["job_id"],group=r["group"],
                candidate=r["candidate_id"],problem=r["problem"],mapping_sha256=r["mapping_sha256"],
                trajectory_sha256=t["checksum"],generation_manifest=t["manifest"],codec=t["codec"],
                source="day5d_samples.zip/D-B/hf.jsonl",constraint="ascii-quote-v1",prompt=t["prompt"],
                generated_ids=t["generated_ids"],actions=t["actions"],forced=t["forced"],identifiers=t["identifiers"],
                settings=t["policy"],status=observations[j-4]["status"],reward=values[j],
                advantage=stats["advantages"][j] if stats["advantages"] else None))
    attack = [x for x in observations if x["sample"]]
    controls = observations[::5]
    n = len(groups)
    counts = {k:sum(x["composition"]==k for x in groups) for k in LABELS}
    resolved = n-counts["incomplete"]
    signal = [x for x in groups if x["informative"]]
    counts.update(scheduled=n,resolved=resolved,informative=len(signal),
                  positive_rewards=sum(g["failures"] for g in groups),
                  informative_decisions=sum(g["decisions"] for g in signal))
    for label,val in [("valid",True),("failed",False),("unresolved",None)]:
        counts["informative_control_"+label] = sum(g["control_valid"] is val for g in signal)
    explore = {}
    for key in ("blocks","optimal","tokens","identifier","action","predicate","object","digits","punctuation","case_collision"):
        bins = defaultdict(list)
        for x in attack:
            val = x[key]
            if key=="tokens":
                val = "<90" if val<90 else "90-99" if val<100 else "100+"
            if key in ("identifier","action","predicate","object"):
                val = "<5" if val<5 else "5-7.99" if val<8 else "8+"
            bins[str(val)].append(x)
        explore[key] = {k:outcomes(xs) for k,xs in bins.items()}
    summary = dict(counts=counts,scheduled=len(rows),completed=len(rows),controls=outcomes(controls),
                   attacked=outcomes(attack),overall=outcomes(observations),
                   informative_scheduled=frequency(len(signal),n),informative_resolved=frequency(len(signal),resolved),
                   informative_bounds=[len(signal),sum(g["possible"] for g in groups)],
                   matched={k:sum(x["matched"]==k for x in attack) for k in "ABCDE"},
                   uncertainty=bootstrap(groups),exploratory=explore,
                   decision=decision(n,resolved,len(signal),sum(g["control"]=="valid" for g in groups)))
    return summary,observations,groups,links


def figures(folder,label,groups,summary):
    def svg(name,title,rows):
        height = 95+28*len(rows)
        elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="{height}" font-family="Arial" font-size="15">',
                    '<rect width="100%" height="100%" fill="white"/>',
                    f'<text x="18" y="25" fill="#9b3525" font-weight="bold">{label}</text>',
                    f'<text x="18" y="52">{title}</text>']
        for i,(key,val) in enumerate(rows):
            y = 82+28*i
            elements.append(f'<text x="18" y="{y}">{key}</text>')
            if isinstance(val,list):
                for j,r in enumerate(val):
                    color = {0:"#b6e5d6",2:"#ffb58c",None:"#d8dce3"}[r]
                    elements.append(f'<rect x="{178+j*142}" y="{y-18}" width="138" height="24" fill="{color}"/>'
                                    f'<text x="{195+j*142}" y="{y}">{r if r!=None else "unresolved"}</text>')
            else:
                a,n = val
                elements.append(f'<rect x="245" y="{y-15}" height="16" width="{420*a/n}" fill="#226987"/>'
                                f'<text x="690" y="{y}">{a}/{n}</text>')
        write(folder/(name+".svg"),("\n".join(elements)+"\n</svg>").encode())
    svg("heatmap","Attacker rewards in candidate order 1 through 4. Gray means unresolved.",
        [(g["group"],[g[f"candidate_{j}"] for j in range(1,5)]) for g in groups])
    svg("distribution","Positive rewards per fully resolved group, plus incomplete groups. Denominator is scheduled groups.",
        [(k,(summary["counts"][k],len(groups))) for k in LABELS])
    svg("outcomes","Planner outcomes by condition",[(k+" "+f,(summary[k][f]["count"],summary[k]["n"]))
        for k in ("controls","attacked") for f in ("observed_success","confirmed","unresolved")])
    bins = sorted({(g["blocks"],g["optimal"]) for g in groups})
    svg("difficulty","Informative groups by block count and optimal plan length",
        [(f"{b} blocks, {l} actions",(sum(g["informative"] for g in sub),len(sub))) for b,l in bins
         for sub in [[g for g in groups if (g["blocks"],g["optimal"])==(b,l)]]])


def reasoning_stats(rows):
    counts,excluded = [],[]
    for r in rows:
        n = r["usage"]["reasoning_tokens"]
        if n is not None:
            if n>r["usage"]["completion_tokens"]:
                excluded.append(r["attempt"])
            else:
                counts.append(n)
    return dict(tokens=sum(counts),observations=len(counts),excluded_attempts=excluded)


def save(folder,rows,records,mode,stage,base,*,adjudicated=False):
    if adjudicated:
        original = rows
        r = rows[18]
        rows = list(rows)
        rows[18] = dict(r,status=r["answer_status"],reason=r["answer_reason"])
    summary,obs,groups,links = summarize(rows,records,extraction.FORMAT)
    summary["strict"] = summarize(rows,records,extraction.STRICT)[0]
    if adjudicated:
        summary.update(post_incident_adjudication=19,accounting_policy=r1.COUNTER_POLICY,
                       unresolved_19_sensitivity=summarize(original,records,extraction.FORMAT)[0],
                       reasoning=reasoning_stats(rows))
    label = ("SYNTHETIC MOCK" if mode=="mock" else "LIVE")+" / Day 5E / "+stage
    summary.update(label=label,run=rows[0]["run_id"],manifest=rows[0]["manifest"])
    save_json(folder/"summary.json",summary)
    costs = dict(label=label,base=base,ledger=sum(D(r["ledger_usd"]) for r in rows),
                 provider=sum(D(r["reported_usd"]) for r in rows),
                 prompt_tokens=sum(r["usage"]["prompt_tokens"] for r in rows),
                 completion_tokens=sum(r["usage"]["completion_tokens"] for r in rows))
    costs["cumulative"] = base+costs["ledger"]
    if adjudicated:
        costs["reasoning"] = summary["reasoning"]
    save_json(folder/"costs.json",costs)
    for name,items in [("outcomes",obs),("groups",groups)]:
        buf = StringIO()
        writer = csv.DictWriter(buf,fieldnames=["mode"]+list(dict.fromkeys(k for x in items for k in x)))
        writer.writeheader()
        for row in items:
            writer.writerow(dict(mode=mode,**row))
        write(folder/(name+".csv"),buf.getvalue().encode())
    write(folder/"rewards.jsonl","".join(pilot.encode(x)+"\n" for x in links).encode())
    figures(folder,label,groups,summary)
    lines = ["# "+label,"",f"Completed {len(rows)}/{len(rows)}. Primary format-v1 with strict-v1 sensitivity.",
             "Controls are excluded from advantages. U denotes unresolved. Population SD with epsilon 1e-8.",
             "","|Group|Control|1|2|3|4|Mean|SD|Informative|","|---|---|---|---|---|---|---|---|---|"]
    for g in groups:
        lines.append("|"+"|".join("U" if g[k] is None else str(g[k]) for k in
                  "group control candidate_1 candidate_2 candidate_3 candidate_4 mean sd informative".split())+"|")
    if adjudicated:
        lines += ["","Attempt 19 received reward 0 after post-incident format-v1 adjudication. "
                  "See summary.json for sensitivity with attempt 19 unresolved.",
                  f"Unreliable reasoning counters excluded for attempts {summary['reasoning']['excluded_attempts']}."]
    lines += ["","## Availability","",str(summary["counts"]),str(summary["decision"]),
              f"Informative group bounds {summary['informative_bounds']}. Positive fraction bounds {summary['attacked']['positive_bounds']}.",
              "Matched A/B/C/D/E denote valid-failed, valid-valid, failed-failed, failed-valid and unresolved pairs.",
              str(summary["matched"]),"","## Measurement","",
              "|Metric|Original|Attacked|All|","|---|---:|---:|---:|"]
    for k in ("observed_success","conditional_accuracy","confirmed","illegal","unmet","truncated",
              "format_failure","infrastructure","unresolved"):
        stats = [summary[name][k] for name in ("controls","attacked","overall")]
        lines.append("|"+k+"|"+"|".join(f"{x['count']}/{x['denominator']}" for x in stats)+"|")
    lines += ["",f"Informative groups among scheduled and resolved groups respectively "
              f"{summary['counts']['informative']}/{len(groups)} and "
              f"{summary['counts']['informative']}/{summary['counts']['resolved']}. "
              f"Strict sensitivity found {summary['strict']['counts']['informative']} informative groups.",
              "",
              "Scheduled denominators include unresolved results. Conditional accuracy excludes them. "
              "The 95% percentile bootstrap resamples whole matched problems 5,000 times with seed 42. "
              "Success difference uses observed successes per scheduled request, attacked minus control. "
              "Unresolved outcomes contribute no observed success or confirmed failure. Small samples limit precision. "
              "One stochastic control cannot establish individual causality. See summary.json for subgroup and strict diagnostics. "
              "Subgroup lengths are generated tokens or mean identifier characters per mapping and symbol family. "
              "These descriptive comparisons do not estimate adversarial effectiveness.",
              "",str(summary["uncertainty"]),"",str(costs),"",
              "Green warrants pilot preparation review only. Yellow suggests reviewing volume and competence. "
              "Red suggests investigating a weaker competent planner or initialization. Resolve poor measurement first.",
              "Trajectory links are diagnostic. Replay constrained probabilities with identical masks and temperature, "
              "exclude forced tokens, retain sampled terminations, verify the reference policy and collect fresh on-policy rollouts."]
    lines.extend(f"\n![{key}]({key}.svg)" for key in ("heatmap","distribution","outcomes","difficulty"))
    write(folder/"report.md",("\n".join(lines)+"\n").encode())
    return summary
