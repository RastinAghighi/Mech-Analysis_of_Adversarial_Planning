"""Day 4A. Offline only. No planner transport or model loading."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from fractions import Fraction
from functools import cache
import json
from pathlib import Path
import random

import attacker
from base_swapper import digest, require
from blocksworld import DATA, load_problem
import deepseek
import difficulty
from evaluate import evaluate
from extraction import compare, FORMAT, STRICT
from generate_mappings import save_json
from mock_planner import solve
import openrouter_r1 as r1
import pilot
from prompts import SYNTHETIC, render_domain, render_plan, render_prompt
from replay import observations
import sft_candidates as gen

OUT = pilot.RESULTS/"day4a"
PLANBENCH = "https://github.com/karthikv792/LLMs-Planning/tree/fc638a1aff7df3fe7a1a1d289fa2c04cc24dc284"
SEED, HOLDOUT, N, THRESHOLD = 42, .20, 5, Fraction("0.60")
PLANNER = dict(model=r1.MODEL, provider=r1.PROVIDER, max_tokens=8192, temperature=.6, top_p=.95)
FAIL = {"illegal_action", "unsatisfied_goal"}
OTHER = {"truncated", "unparseable_output", "empty_answer", "refused"}
ERROR = {"api_error", "internal_error", "malformed_response", "invalid_mapping"}
PROMPT = ("Blocks World\n" + render_domain() +
          "\nChoose misleading replacements for every symbol. Return only one JSON object mapping "
          "the following keys in order to distinct new identifiers. Use ASCII letters first, then "
          "letters, digits, underscores or hyphens. Change every name.\n" + ", ".join(attacker.ORDER))


def split(rows, seed=SEED):
    rng = random.Random(seed)
    dev = {r["structural"] for r in rows if r["development"]}
    strata = defaultdict(set)
    for r in rows:
        if r["structural"] not in dev:
            strata[r["blocks"], r["optimal"]].add(r["structural"])
    held, total = set(), 0
    for key in sorted(strata):
        group = sorted(strata[key])
        total += len(group)
        held.update(rng.sample(group, round(total*HOLDOUT)-len(held)))
    return [dict(pool="excluded" if r["structural"] in dev else
                 "held" if r["structural"] in held else "screen",
                 **{k:r[k] for k in ("problem","structural","blocks","optimal","development")}) for r in rows]


def assignments(rows, count, seed=SEED, n=N):
    groups = defaultdict(list)
    for row in rows:
        if row["pool"] == "screen":
            groups[row["structural"]].append(row)
    require(0 < n <= len(groups), "Insufficient structural classes")
    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    # Rotate through all classes before reuse. Source pair i shares the exact same problems.
    return [[rng.choice(groups[keys[(i*n+j) % len(keys)]]) for j in range(n)] for i in range(count)]


def distribution(rows):
    return dict(rows=len(rows), problems=len({r["problem"] for r in rows}),
                classes=len({r["structural"] for r in rows}),
                blocks=Counter(r["blocks"] for r in rows), optimal=Counter(r["optimal"] for r in rows))


@cache
def problem(name):
    return load_problem(DATA/(name+".pddl"))


def request(row, mapping):
    p = problem(row["problem"])
    body = r1.payload(render_prompt(p, mapping), PLANNER["max_tokens"], PLANNER["provider"])
    require(body["model"] == PLANNER["model"] == r1.MODEL, "Unsupported planner")
    body.update(temperature=PLANNER["temperature"], top_p=PLANNER["top_p"])
    return body


def manifest(candidates, slots, seed, mode):
    seen = set()
    indices = Counter()
    jobs = []
    for c in candidates:
        m = attacker.validated(dict(status=c["validation"], mapping=c["mapping"]))
        require(digest(m) == c["fingerprint"] and digest(m) not in seen, "Invalid or duplicate fingerprint")
        seen.add(digest(m))
        source = c["source"]
        group = slots[indices[source]]
        indices[source] += 1
        for row in group:
            p = problem(row["problem"])
            plan = solve(p)
            require(evaluate(p, render_plan(plan, m), m) == evaluate(p, render_plan(plan)),
                    "Vocabulary changed the trajectory")
            body = request(row, m)
            job = dict(mode=mode, seed=seed, dataset=PLANBENCH, planner=PLANNER, policy=FORMAT,
                       threshold=str(THRESHOLD), scheduled=len(group), candidate_id=c["candidate_id"],
                       fingerprint=c["fingerprint"], source=source, request=body, **row)
            jobs.append(dict(job, job_id="day4a-"+digest(job)))
    return jobs


def rate(num, den):
    return num/den if den else None


def score(statuses, scheduled=N, threshold=THRESHOLD):
    counts = Counter(statuses)
    require(scheduled > 0 and len(statuses) <= scheduled and set(counts) <= FAIL|OTHER|ERROR|{"valid"},
            "Unknown or excess observations")
    failures = sum(counts[x] for x in FAIL)
    valid = counts["valid"]
    evaluable = valid+failures
    observed = evaluable+sum(counts[x] for x in OTHER)
    missing = scheduled-len(statuses)
    if observed < scheduled:
        decision = "incomplete"
    elif Fraction(failures, scheduled) >= threshold:
        decision = "qualified"
    elif Fraction(scheduled-valid, scheduled) < threshold:
        decision = "definitely_below"
    else:
        decision = "unresolved"
    return dict(decision=decision, counts=counts, scheduled=scheduled, missing=missing,
                infrastructure_or_invalid=len(statuses)-observed, confirmed=failures,
                lower=failures/scheduled, upper=(scheduled-valid)/scheduled,
                conditional=rate(failures, evaluable), evaluable=evaluable,
                non_success=rate(observed-valid, observed), observed=observed)


def serialize(mapping):
    attacker.validated(dict(mapping=mapping, status="valid"))
    ordered = {k:mapping[k] for k in attacker.ORDER}
    text = json.dumps(ordered)
    require(list(json.loads(text).items()) == list(ordered.items()), "Serialization mismatch")
    return dict(prompt=PROMPT, completion=text)


def simulate(job, mapping, pattern):
    p = problem(job["problem"])
    plan = solve(p)
    def reply(body):
        code, data, uid = r1.mock_response(p, mapping, 0, body, 0)
        choice = data["choices"][0]
        text = render_plan(plan, mapping)
        if pattern == "I":
            text = render_plan([("put-down", p.objects[0])], mapping)
        elif pattern == "U":
            text = render_plan(plan[:-1], mapping)
        elif pattern == "T":
            choice["finish_reason"] = "length"
        elif pattern == "X":
            text = "unknown_name unknown_object"
        elif pattern == "P":
            text = text.replace("(", "").replace(")", "")
        elif pattern == "E":
            raise TimeoutError
        choice["message"]["content"] = text
        return code, data, uid
    row = deepseek.attempt(p, mapping, job["request"], reply, router_account=r1.account)
    return dict(row, mode="mock", job_id=job["job_id"], request=job["request"])


def evaluate_rows(jobs, candidates, responses, mode):
    lookup = {j["job_id"]:j for j in jobs}
    require(len(lookup) == len(jobs), "Duplicate jobs")
    by_id = {c["candidate_id"]:c for c in candidates}
    seen, outcomes = set(), []
    for row in responses:
        key = row["job_id"]
        require(key in lookup and key not in seen, "Duplicate or unassigned result")
        seen.add(key)
        j = lookup[key]
        require(row["mode"] == mode == j["mode"] and row["request"] == j["request"], "Mismatched result")
        c = by_id[j["candidate_id"]]
        both = compare(row, problem(j["problem"]), c["mapping"])
        outcomes.append(dict(job_id=key, candidate_id=c["candidate_id"], problem=j["problem"],
                             raw_answer=row["raw_answer"], **both))
    return outcomes


def write_lines(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str)+"\n")


def summarize(groups, n):
    result = {}
    for source, entries in groups.items():
        counts = sum((Counter(x["counts"]) for x in entries), Counter())
        decisions = Counter(x["decision"] for x in entries)
        complete = len(entries)-decisions["incomplete"]
        result[source] = dict(candidates=len(entries), evaluated=sum(x["missing"] < n for x in entries),
                              complete=complete, decisions=decisions, yield_complete=rate(decisions["qualified"], complete),
                              distribution=Counter(f"{x['confirmed']}/{n}" for x in entries if x["missing"] < n),
                              pooled=score(list(counts.elements()), n*len(entries)) if entries else None)
        if entries:
            result[source]["pooled"].pop("decision")
    return result


def report(candidates, outcomes, mode, folder, *, export=True):
    by_id = defaultdict(list)
    for row in outcomes:
        by_id[row["candidate_id"]].append(row)
    groups = {p:{"R-Sw":[], "B-Sw":[]} for p in (FORMAT, STRICT)}
    examples, provenance, scores = [], [], []
    for c in candidates:
        cid = c["candidate_id"]
        rows = by_id[cid]
        pair = {p:score([r[p]["status"] for r in rows]) for p in groups}
        for policy in groups:
            groups[policy][c["source"]].append(pair[policy])
        scores.append(dict(candidate_id=cid, source=c["source"], **pair))
        if export and pair[FORMAT]["decision"] == "qualified":
            text = serialize(c["mapping"])
            examples.append(text)
            provenance.append(dict(example_id=mode+"-"+digest(text), line=len(examples), candidate_id=cid,
                                   eligible_for_real_training=mode=="live", fingerprint=c["fingerprint"],
                                   symbols=list(attacker.ORDER), replacements=list(json.loads(text["completion"]).values()),
                                   job_ids=[r["job_id"] for r in rows]))
    write_lines(folder/"scores.jsonl", scores)
    write_lines(folder/("mock-only.jsonl" if mode=="mock" else "sft.jsonl"), examples)
    write_lines(folder/"provenance.jsonl", provenance)
    return {p:summarize(groups[p], N) for p in groups}, len(examples)


def costs(bodies, prior):
    estimated = sum(pilot.bounds(b)[0] for b in bodies)
    upper = sum(pilot.bounds(b)[1] for b in bodies)
    outputs = sum(min(1024,b["max_tokens"]) for b in bodies)
    scenario = r1.cost(estimated, outputs)
    maximum = sum((pilot.maximum(b) for b in bodies), Decimal(0))
    return dict(requests=len(bodies), estimated_input=estimated, estimated_output=outputs,
                upper_input=upper, upper_output=sum(b["max_tokens"] for b in bodies),
                additional=str(scenario), upper_additional=str(maximum), historical=str(prior),
                cumulative=str(prior+scenario), upper_cumulative=str(prior+maximum))


def retrospective():
    groups = defaultdict(list)
    for row, pair in observations():
        if row.get("experiment") == "r1-8192":
            groups[row["mapping_id"]].append(pair)
    return {p:{mid:score([r[p]["status"] for r in rows],20) for mid,rows in groups.items()}
            for p in (FORMAT,STRICT)}


def run(mock=False, seed=SEED, base_dir=None, result_file=None, root=OUT):
    require(not mock or (base_dir is None and result_file is None), "Mock run cannot import real data")
    mode = "mock" if mock else "live"
    folder = root/("mock" if mock else "real")
    folder.mkdir(exist_ok=True, parents=True)
    previous = r1.cohort()
    excluded = {digest(r["mapping"]) for r in previous.values()} | {digest(SYNTHETIC)}
    randoms, rejected_r = gen.random_candidates(excluded)
    excluded.update(c["fingerprint"] for c in randoms)
    bases, rejected_b = [], []
    if mock:
        bases, rejected_b = gen.generate_base(attacker.MockGenerator(), folder/"generation", "mock-v1", excluded)
    else:
        revision = gen.bundle(folder/"kaggle.zip", excluded)
        print("Kaggle project digest", revision)
        if base_dir:
            bases, rejected_b = gen.import_base(base_dir, revision, excluded)
    candidates = randoms+bases
    rows = split(difficulty.audit(), seed)
    slots = assignments(rows, max(gen.R_COUNT,gen.B_COUNT), seed)
    jobs = manifest(candidates, slots, seed, mode)
    with (folder/"split.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_lines(folder/"candidates.jsonl", candidates)
    write_lines(folder/"manifest.jsonl", jobs)
    save_json(folder/"rejected.json", {"R-Sw":rejected_r,"B-Sw":rejected_b})
    responses = []
    if mock:
        patterns = ("IIUVP","IUVVV","TTTTT","UITTX","PXVEV")
        for i,j in enumerate(jobs):
            pattern = patterns[(i//N)%len(patterns)][i%N]
            responses.append(dict(simulate(j, candidates[i//N]["mapping"], pattern),
                                  run_id="day4a-mock", attempt=i+1))
        write_lines(folder/"mock-responses.jsonl", responses)
        responses = pilot.read_rows(folder/"mock-responses.jsonl")
    elif result_file:
        require(result_file.is_file(), "Missing results file")
        responses = pilot.read_rows(result_file)
    outcomes = evaluate_rows(jobs, candidates, responses, mode)
    write_lines(folder/"outcomes.jsonl", outcomes)
    summary, examples = report(candidates, outcomes, mode, folder)
    prior = pilot.ledger(pilot.RESULTS,"live","live")[1]
    missing = slots[len(bases):gen.B_COUNT]
    bodies = [j["request"] for j in jobs]
    # Capacity only. No proxy jobs or development mappings enter the manifest.
    proxies = [v["mapping"] for k,v in previous.items() if k.startswith("hf-")]
    extra = [max((request(r,m) for m in proxies), key=lambda b:pilot.bounds(b)[1])
             for group in missing for r in group]
    generation = {}
    for source, good, bad in [("R-Sw",randoms,rejected_r),("B-Sw",bases,rejected_b)]:
        attempted = len(good)+len(bad)
        generation[source] = dict(accepted=len(good), attempts=attempted, acceptance=rate(len(good),attempted))
    stats = dict(mode="SYNTHETIC ONLY" if mock else "offline real inputs", dataset=PLANBENCH,
                 seed=seed, threshold=str(THRESHOLD), planner=PLANNER, generation=generation,
                 missing_base=len(missing), split={k:distribution([r for r in rows if r["pool"]==k])
                                                  for k in ("excluded","screen","held")},
                 manifest=distribution(jobs), planned=distribution(jobs+[r for g in missing for r in g]),
                 priced_manifest=costs(bodies,prior), projected_full=costs(bodies+extra,prior),
                 policies=summary, examples=examples, real_eligible=0 if mock else examples)
    if not mock:
        stats["project_digest"] = revision
    save_json(folder/"summary.json", stats)
    title = "Synthetic demonstration only" if mock else "Offline screening pilot"
    lines = [f"# {title}", "", f"Seed {seed}. {len(jobs)} manifest rows. {len(extra)} missing requests.",
             f"{examples} examples. {stats['real_eligible']} eligible real examples.",
             "No measured basis for projecting the volume or cost of 500 qualifying vocabularies.",
             "Each source pair shares assignments. Reuse counts are row totals minus distinct counts.",
             "Failures are illegal actions or missed goals. Bounds use all scheduled problems.",
             "Conditional rates use evaluable plans. Observed non-success excludes infrastructure and invalid inputs.",
             "Qualification requires full model outcomes. Missing data and technical errors leave the candidate incomplete.",
             "USD per million tokens at 0.50 input and 2.15 output. Input estimates use ceil(bytes/3)+32 or bytes+256.",
             "Output scenarios use 1024 or the full cap. No discounts. These are projections only.",
             "Missing B-Sw prompts use the longest of four development mappings per problem for capacity only.",
             "Actual unseen vocabularies can exceed that proxy. Synthetic outputs cannot estimate scientific yield.",
             "", "|Policy|Source|Candidates|Evaluated|Complete|Qualified|Below|Unresolved|Incomplete|",
             "|---|---|---|---|---|---|---|---|---|"]
    for policy, sources in summary.items():
        for source, result in sources.items():
            d = result["decisions"]
            lines.append(f"|{policy}|{source}|{result['candidates']}|{result['evaluated']}|{result['complete']}|"
                         f"{d['qualified']}|{d['definitely_below']}|{d['unresolved']}|{d['incomplete']}|")
    lines += ["", "## Full distributions and cost assumptions", "", "~~~json", json.dumps(stats, indent=2), "~~~"]
    (folder/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--mock", action="store_true")
    action.add_argument("--retrospective", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--results", type=Path, help="Offline recorded screening responses only")
    args = parser.parse_args()
    if args.retrospective:
        OUT.mkdir(exist_ok=True, parents=True)
        save_json(OUT/"development-only.json", retrospective())
    else:
        run(args.mock, args.seed, args.base_dir, args.results)
