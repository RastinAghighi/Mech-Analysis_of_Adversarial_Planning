"""Audit the fixed Kaggle cohort and construct the Day 3C comparison."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import attacker
from blocksworld import describe
from deepseek import FLASH, payload
from evaluate import evaluate
from generate_mappings import metrics, read_records
from prompts import IDENTITY, SYNTHETIC, render_prompt

ROOT = Path(__file__).parent / "results"
RUN = "hf-988a2b4ef2dee980"
REVISION = "0c6f8be4f779b588c152c0f8838d95cd1e1b76dc"
EXPERIMENT = "base-swapper-8192"
CONTROL_RUN = "live-b7d933bab17d76b1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def audit_row(row, cfg, i):
    mid = row["mapping_id"]
    require(mid == f"{cfg['run_id']}-{i+1:04d}", f"Duplicate or unexpected mapping ID {mid}")
    for k, v in cfg.items():
        require(k in row and row[k] == v, f"{mid}: inconsistent {k}")
    require(row["seed"] == cfg["seed_base"]+i, f"{mid}: seed")
    history = row["history"]
    require(list(history) == list(attacker.ORDER), f"{mid}: incomplete or reordered history")
    accepted = {}
    for symbol, trials in history.items():
        label = f"{mid} {symbol}"
        require(1 <= len(trials) <= cfg["max_attempts"], f"{label}: attempt count")
        for j, trial in enumerate(trials):
            raw = trial["raw"]
            value, reason = attacker.check(raw, symbol, accepted)
            if trial["limit_reached"]:
                reason = "token_limit"
            norm = "strip" if isinstance(raw, str) and raw != value else None
            require((value, reason, norm, reason is None) ==
                    (trial["value"], trial["reason"], trial["normalization"], trial["accepted"]),
                    f"{label}: inconsistent attempt {j+1}")
            if reason is None:
                require(j == len(trials)-1, f"{label}: generation after acceptance")
                accepted[symbol] = value
        require(symbol in accepted or len(trials) == cfg["max_attempts"], f"{label}: early stop")
    missing = [s for s in attacker.ORDER if s not in accepted]
    require(row["first_outputs"] == {s: h[0]["raw"] for s, h in history.items()}, f"{mid}: first outputs")
    require(row["mapping"] == accepted and row["missing"] == missing, f"{mid}: mapping/history mismatch")
    require(row["status"] == ("failed" if missing else "valid"), f"{mid}: incorrect status")
    require(set(row["replacement_tokens"]) == set(accepted), f"{mid}: token length keys")
    for key in ("generated_tokens", "latency_s"):
        require(sum(t[key] for h in history.values() for t in h) == row[key], f"{mid}: {key}")
    if not missing:
        attacker.validated(row)


def load_cohort(folder=ROOT / "base_swapper"):
    cfg = json.loads((folder / "hf-config.json").read_text(encoding="utf-8"))
    template = cfg.pop("prompt_template")
    require(template == attacker.TEMPLATE and cfg["template_sha256"] == sha256(template.encode()).hexdigest(),
            "Unexpected attacker template")
    require(cfg["run_id"] == RUN == "hf-" + digest({k: v for k, v in cfg.items() if k != "run_id"})[:16]
            and cfg["project_revision"] == REVISION and cfg["mode"] == "hf"
            and cfg["symbol_order"] == list(attacker.ORDER), "Unexpected HF configuration/run")
    path = folder / "hf.jsonl"
    require(path.is_file(), f"Missing {path}")
    rows = read_records(path)
    require(len(rows) == 5, "Expected five Kaggle records")
    for i, row in enumerate(rows):
        audit_row(row, cfg, i)
    require([r["status"] for r in rows] == ["failed"] + ["valid"]*4, "Unexpected cohort membership")
    summary = json.loads((folder / "hf-summary.json").read_text(encoding="utf-8"))
    require(metrics(rows) == summary, "hf-summary.json disagrees with JSONL histories")
    rejections = Counter(t["reason"] for r in rows for h in r["history"].values() for t in h)
    require((summary["symbols"], summary["calls"], summary["first_accepted"], summary["final_accepted"],
             rejections["duplicate"], round(88*summary["invalid_format_rate"])) == (70, 88, 57, 69, 16, 3),
            "Unexpected generation counts")
    expected = [["symbol", *[r["mapping_id"]+" "+r["status"] for r in rows]]]
    expected.extend([s, *[r["mapping"].get(s, "") for r in rows]] for s in attacker.ORDER)
    with (folder / "hf-vocabulary.csv").open(encoding="utf-8-sig", newline="") as file:
        require(list(csv.reader(file)) == expected, "hf-vocabulary.csv disagrees with JSONL")
    return {r["mapping_id"]: r for r in rows if r["status"] == "valid"}


def historical(control_jobs, root=ROOT):
    path = root / "live.flash-8192.jsonl"
    require(path.is_file(), f"Missing {path}")
    rows = read_records(path)
    require(len(rows) == len(control_jobs) == 40, "Expected 40 historical 8192 controls")
    for row, (problem, condition, body) in zip(rows, control_jobs):
        label = f"{problem.id} {condition}"
        require((row["mode"], row["experiment"], row["run_id"], row["problem"], row["blocks"],
                 row["condition"], row["mapping_id"], row["model"], row["request"]) ==
                ("live", "flash-8192", CONTROL_RUN, problem.id, len(problem.objects),
                 condition, condition+"-v1", FLASH, body) and body["max_tokens"] == 8192,
                f"Incompatible historical control: {label}")
        mapping = IDENTITY if condition == "original" else SYNTHETIC
        replay = evaluate(problem, row["raw_answer"], mapping)
        require(row["returned_model"] == FLASH, f"Unexpected returned model for {label}")
        require(row["finish_reason"] == "stop" and
                (row["status"], row["index"], row["reason"], row["states"]) ==
                (replay.status, replay.index, replay.reason, [describe(s) for s in replay.states]),
                f"Historical validation mismatch: {label}")
    return rows


def build_jobs(control_jobs, cohort):
    # Alternating problem sizes. Rotate once per pair of sizes to balance positions within size.
    ids = list(cohort)
    for i, (problem, _, _) in enumerate(control_jobs[::2]):
        shift = (i//2 + 2*(i % 2)) % len(ids)
        for mid in ids[shift:] + ids[:shift]:
            yield problem, mid, payload(FLASH, render_prompt(problem, cohort[mid]["mapping"]), 8192)


def metadata(run_id, record, problem, body):
    source = {k: record[k] for k in ("run_id", "project_revision", "model", "model_revision",
                                     "tokenizer_revision", "seed", "version", "mapping")}
    fingerprint = digest(record["mapping"])
    return dict(mapping_id=record["mapping_id"], provenance=source, mapping_sha256=fingerprint,
                prompt_sha256=digest(body["messages"]),
                evaluation_id=digest([run_id, record["mapping_id"], fingerprint, problem.id, body]))
