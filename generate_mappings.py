"""Generate Base-Swapper mappings. The default path uses only the standard library."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
from statistics import mean

from attacker import (ORDER, TEMPLATE, VERSION, MockGenerator, generate_mapping,
                      load_hf, settings, validated)

DEFAULT = Path(__file__).parent / "results" / "base_swapper"


def metrics(records):
    groups = [history for r in records for history in r["history"].values()]
    trials = [t for group in groups for t in group]
    rejected = Counter(t["reason"] for t in trials)
    names = [value for r in records for value in r["mapping"].values()]
    lengths = [n for r in records for n in r["replacement_tokens"].values() if n is not None]
    valid = [set(r["mapping"].values()) for r in records if r["status"] == "valid"]
    distances = [1-len(a & b)/len(a | b) for a, b in combinations(valid, 2)]
    n, calls = len(groups), len(trials)

    def aggregate(key, fn):
        return fn(r[key] for r in records) if all(r[key] is not None for r in records) else None

    return dict(mode=records[0]["mode"], run_id=records[0]["run_id"],
                mappings=len(records), valid=len(valid), failed=len(records)-len(valid),
                symbols=n, calls=calls, first_accepted=sum(g[0]["accepted"] for g in groups),
                final_accepted=len(names), first_acceptance=sum(g[0]["accepted"] for g in groups)/n,
                final_acceptance=len(names)/n, duplicate_rate=rejected["duplicate"]/calls,
                unchanged_rate=rejected["unchanged"]/calls,
                invalid_format_rate=sum(rejected[k] for k in ("empty", "malformed", "invalid_format"))/calls,
                limit_rate=rejected["token_limit"]/calls, attempts_per_symbol=calls/n,
                mean_characters=mean(map(len, names)) if names else None,
                mean_tokenizer_length=mean(lengths) if lengths else None,
                unique_replacements=len(set(names)), diversity_pairs=len(distances),
                mean_jaccard_distance=mean(distances) if distances else None,
                generated_tokens=aggregate("generated_tokens", sum),
                inference_s=aggregate("latency_s", sum), peak_allocated_bytes=aggregate("peak_allocated_bytes", max))


def read_records(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        rows = []
        for line in file:
            if not line.endswith("\n"):
                raise ValueError("Partial mapping record. Inspect the last JSONL line before resuming.")
            rows.append(json.loads(line))
        return rows


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(generator, output=DEFAULT, count=5, seed=42, attempts=3, max_new_tokens=32,
        project_revision=None):
    if min(count, attempts, max_new_tokens) < 1 or not 0 <= seed <= 2**63-count:
        raise ValueError("Use positive limits and nonnegative seeds within signed 64-bit range")
    config = dict(generator.info, seed_base=seed, symbol_order=list(ORDER), version=VERSION,
                  settings=settings(max_new_tokens), max_attempts=attempts, project_revision=project_revision,
                  template_sha256=sha256(TEMPLATE.encode()).hexdigest())
    mode = config["mode"]
    if mode not in ("mock", "hf"):
        raise ValueError("Unexpected generation mode")
    run_id = mode + "-" + sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{mode}.jsonl"
    metadata = output / f"{mode}-config.json"
    rows = read_records(path)
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8"))["run_id"] != run_id:
        raise ValueError("Incompatible configuration. Choose a separate output directory.")
    for i, row in enumerate(rows):
        if (row["run_id"], row["mapping_id"], row["seed"], row["mode"]) != (
                run_id, f"{run_id}-{i+1:04d}", seed+i, mode) or row["status"] not in ("valid", "failed"):
            raise ValueError("Incompatible or out-of-order mapping journal")
    if not metadata.exists():
        save_json(metadata, dict(config, run_id=run_id, prompt_template=TEMPLATE))
    for i in range(len(rows), count):
        result = generate_mapping(generator, i, seed+i, config["settings"], attempts)
        record = dict(config, **result, run_id=run_id, mapping_id=f"{run_id}-{i+1:04d}")
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
        rows.append(record)
    summary = metrics(rows)
    save_json(output / f"{mode}-summary.json", summary)
    with (output / f"{mode}-vocabulary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["symbol", *[r["mapping_id"]+" "+r["status"] for r in rows]])
        for symbol in ORDER:
            writer.writerow([symbol, *[r["mapping"].get(symbol, "") for r in rows]])
    return rows, summary


def demo(path):
    from blocksworld import DATA, load_problem
    from evaluate import PLAN, evaluate
    from prompts import render_plan, render_prompt

    rows = read_records(path)
    good = next(r for r in rows if r["status"] == "valid")
    bad = next(r for r in rows if r["status"] == "failed")
    mapping = validated(good)
    print("Mock valid", good["mapping_id"], mapping)
    print("Mock failed", bad["mapping_id"], bad["mapping"], "missing", bad["missing"])
    try:
        validated(bad)
    except ValueError as error:
        print("Rejected:", error)
    else:
        raise RuntimeError("Failed mapping was accepted")
    problem = load_problem(DATA / "generated_basic/instance-1.pddl")
    print("Original prompt\n" + render_prompt(problem))
    print("Renamed prompt\n" + render_prompt(problem, mapping))
    original, renamed = render_plan(PLAN), render_plan(PLAN, mapping)
    a, b = evaluate(problem, original), evaluate(problem, renamed, mapping)
    print("Original plan", original, "Renamed plan", renamed, sep="\n")
    print(a.status, b.status, "Identical canonical trajectories:", a.states == b.states, "states:", len(a.states))
    if a.status != "valid" or a != b:
        raise RuntimeError("Paired validation failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=["mock", "hf"], default="mock")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--demo", action="store_true", help="Default mock fixture with one failed record")
    args = parser.parse_args()
    if args.demo and (args.mode != "mock" or args.count < 3):
        parser.error("Demo requires mock mode and at least three mappings")
    if args.mode == "hf":
        token = os.environ.get("HF_TOKEN")
        if not token:
            parser.error("Explicit HF mode requires HF_TOKEN")
        generator = load_hf(token, args.revision)
    else:
        generator = MockGenerator()
    _, summary = run(generator, args.output, args.count, args.seed, args.attempts, args.max_new_tokens)
    print(json.dumps(summary, indent=2))
    if args.demo:
        demo(args.output / "mock.jsonl")


if __name__ == "__main__":
    main()
