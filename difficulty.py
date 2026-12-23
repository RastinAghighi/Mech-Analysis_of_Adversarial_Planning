"""Offline PlanBench audit. No plan text is exported."""
from collections import Counter, deque
import csv
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from statistics import mean, median, stdev

from blocksworld import DATA, load_problem, validate
from mock_planner import solve

OUT = Path(__file__).parent / "results" / "difficulty"
EXPECTED = {3: [8, 4, 8, 4, 8, 6, 6, 2, 4, 6], 4: [4, 4, 10, 10, 2, 10, 8, 8, 10, 8]}


def population():
    for folder, end in (("generated_basic_3", 100), ("generated_basic", 500)):
        for i in range(1, end+1):
            yield DATA / folder / f"instance-{i}.pddl", i <= 10


def stacks(problem):
    above = {f[2]: f[1] for f in problem.initial if f[0] == "on"}
    towers = []
    for fact in sorted(problem.initial):
        if fact[0] == "ontable":
            tower = fact[1]
            while tower[-1] in above:
                tower += above[tower[-1]]
            towers.append(tower)
    return tuple(towers)


def independent_length(problem):
    """BFS over stacks, moving one top block in two actions per edge."""
    if ("handempty",) not in problem.initial or any(f[0] != "on" for f in problem.goal):
        raise ValueError("Only empty-hand starts and positive on-goals supported")
    start = stacks(problem)
    pending, seen = deque([(start, 0)]), {start}
    while pending:
        state, depth = pending.popleft()
        if all(any(y+x in tower for tower in state) for _, x, y in problem.goal):
            return depth
        for i, tower in enumerate(state):
            rest = list(state)
            rest[i] = tower[:-1]
            for j in range(len(rest)+1):
                if j == i or (j == len(rest) and len(tower) == 1):
                    continue
                new = rest + [""]
                new[j] += tower[-1]
                key = tuple(sorted(filter(None, new)))
                if key not in seen:
                    seen.add(key)
                    pending.append((key, depth+2))
    return None


def signatures(p):
    def encode(names):
        mapping = dict(zip(p.objects, names))
        return tuple(tuple(sorted((f[0], *(mapping[x] for x in f[1:])) for f in fs))
                     for fs in (p.initial, p.goal))
    return encode(p.objects), min(map(encode, permutations(p.objects)))


def audit():
    rows = []
    for path, dev in population():
        p = load_problem(path)
        plan = solve(p)
        if validate(p, plan).status != "valid" or independent_length(p) != len(plan):
            raise ValueError(f"Validation or independent shortest path mismatch: {p.id}")
        exact, structural = signatures(p)
        rows.append(dict(problem=p.id, development=dev, blocks=len(p.objects), optimal=len(plan),
                         goals=len(p.goal), initial_satisfied=len(p.goal & p.initial),
                         clear=sum(f[0] == "clear" for f in p.initial),
                         heights="+".join(map(str, sorted(map(len, stacks(p)), reverse=True))),
                         solvable=True, file_hash=sha256(path.read_bytes()).hexdigest(),
                         exact=sha256(repr(exact).encode()).hexdigest(),
                         structural=sha256(repr(structural).encode()).hexdigest()))
    for k, lengths in EXPECTED.items():
        observed = [r["optimal"] for r in rows if r["development"] and r["blocks"] == k]
        if observed != lengths:
            raise ValueError(f"{k} blocks: {observed} vs expected {lengths}")
    for key in ("file_hash", "exact", "structural"):
        counts = Counter(r[key] for r in rows)
        for row in rows:
            row[key+"_count"] = counts[row[key]]
    return rows


def main():
    rows = audit()
    OUT.mkdir(parents=True, exist_ok=True)
    summaries, distributions = [], []
    lines = ["# PlanBench configured population", "", "Shortest lengths in primitive actions. SD is sample SD.",
             "Exact groups ignore PDDL formatting and preserve labels. Structural groups allow all object permutations.",
             "All searches solved the problems and agreed on lengths. The local validator accepted every shortest plan.",
             "The five-block files are upstream observations only. No additional problems were generated.", "",
             "|Subset|Blocks|N|Mean|Median|SD|Distinct exact|Distinct structural|Length (count)|",
             "|---|---|---|---|---|---|---|---|---|"]
    for subset, dev in (("development", True), ("remaining", False), ("complete", None)):
        for size in ("all", 3, 4, 5):
            group = [r for r in rows if dev in (None, r["development"]) and size in ("all", r["blocks"])]
            if not group:
                continue
            lengths = [r["optimal"] for r in group]
            summary = dict(subset=subset, blocks=size, n=len(group), mean=mean(lengths),
                           median=median(lengths), sd=stdev(lengths), shortest=min(lengths), longest=max(lengths))
            for key in ("file_hash", "exact", "structural"):
                summary[key+"_distinct"] = len({r[key] for r in group})
            for key in ("optimal", "goals", "initial_satisfied", "clear", "heights", "solvable"):
                dist = Counter(r[key] for r in group)
                distributions.extend(dict(subset=subset, blocks=size, feature=key, value=k, count=v)
                                     for k, v in sorted(dist.items()))
                if key in ("goals", "clear", "initial_satisfied"):
                    summary[key+"_mean"] = mean(r[key] for r in group)
            hist = ", ".join(f"{k} ({v})" for k, v in sorted(Counter(lengths).items()))
            summaries.append(summary)
            lines.append(f"|{subset}|{size}|{len(group)}|{mean(lengths):.3f}|{median(lengths)}|{stdev(lengths):.2f}|"
                         f"{summary['exact_distinct']}|{summary['structural_distinct']}|{hist}|")
    dev = [r for r in rows if r["development"]]
    others = {r["structural"] for r in rows if not r["development"]}
    lines += ["", f"{sum(r['structural'] in others for r in dev)} development problems share a structural class with the remaining population.",
              "The development mix is 50% three-block, versus 1/6 in the population. Compare within size before pooling.",
              "See distributions.csv for goal counts, initially satisfied goals, clear blocks and sorted stack heights."]
    for name, data in (("problems", rows), ("summary", summaries), ("distributions", distributions)):
        with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (OUT/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
