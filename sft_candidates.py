"""Day 4A candidate generation shared by the offline pilot and Kaggle."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

import attacker
from base_swapper import audit_row, digest, require
import generate_mappings as generation
import random_swapper

# Provisional settings. The two sources use independent, new seed ranges.
R_COUNT, B_COUNT, MAX_TRIES = 50, 50, 100
R_SEED, B_SEED = 4101, 5101
FILES = ("sft_candidates.py", "generate_mappings.py", "attacker.py", "base_swapper.py",
         "random_swapper.py", "prompts.py", "evaluate.py", "blocksworld.py", "deepseek.py",
         "data/generated_domain.pddl")


def select(rows, excluded, target, source):
    seen = set(excluded)
    accepted, rejected = [], []
    for row in rows:
        if len(accepted) == target:
            break
        reason = None
        try:
            mapping = attacker.validated(row)
            fingerprint = digest(mapping)
            if fingerprint in seen:
                reason = "previous or duplicate mapping"
        except ValueError as error:
            reason = str(error)
        if reason:
            rejected.append(dict(mapping_id=row["mapping_id"], reason=reason, missing=row.get("missing", [])))
            continue
        seen.add(fingerprint)
        accepted.append(dict(candidate_id=row["mapping_id"], source=source, seed=row["seed"],
                             mapping={s: mapping[s] for s in attacker.ORDER}, fingerprint=fingerprint,
                             validation="valid", generation={k:v for k,v in row.items() if k != "mapping"}))
    return accepted, rejected


def random_candidates(excluded, count=R_COUNT):
    draws = (dict(r, status="valid") for r in random_swapper.generate(range(R_SEED, R_SEED+count+100)))
    accepted, rejected = select(draws, excluded, count, "R-Sw")
    require(len(accepted) == count, "Insufficient unique random draws")
    return accepted, rejected


def project_hash(root, exclusions):
    return digest([[(f, sha256((root/f).read_bytes()).hexdigest()) for f in FILES], sorted(exclusions)])


def bundle(path, exclusions):
    root = Path(__file__).resolve().parent
    revision = project_hash(root, exclusions)
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        for name in FILES:
            z.write(root/name, name)
        z.writestr("excluded.json", json.dumps(sorted(exclusions)))
    return revision


def generate_base(generator, folder, revision, excluded, target=B_COUNT, limit=MAX_TRIES):
    """Extend the original append-only journal one mapping at a time."""
    mode = generator.info["mode"]
    rows = generation.read_records(folder/f"{mode}.jsonl")
    require(0 < target and 0 < limit and len(rows) <= limit, "Invalid candidate limits or resume")
    for n in range(max(1, len(rows)), limit+1):
        rows, _ = generation.run(generator, folder, count=n, seed=B_SEED, project_revision=revision)
        accepted, rejected = select(rows, excluded, target, "B-Sw")
        stats = dict(attempts=len(rows), accepted=len(accepted), rejected=rejected,
                     symbol_rejections=Counter(t["reason"] for r in rows for h in r["history"].values()
                                               for t in h if not t["accepted"]),
                     acceptance=len(accepted)/len(rows), target=target, limit=limit, mode=mode)
        generation.save_json(folder/"selection.json", stats)
        print(f"{mode} {len(rows)}/{limit} attempts, {len(accepted)}/{target} unique, {len(rejected)} rejected")
        if len(accepted) == target:
            break
    generation.save_json(folder/"selected.json", accepted)
    return accepted, rejected


def import_base(folder, revision, excluded, target=B_COUNT):
    cfg = json.loads((folder/"hf-config.json").read_text(encoding="utf-8"))
    require(cfg.pop("prompt_template") == attacker.TEMPLATE, "Wrong attacker prompt")
    expected = dict(mode="hf", model=attacker.MODEL, tokenizer=attacker.MODEL, seed_base=B_SEED,
                    version=attacker.VERSION, symbol_order=list(attacker.ORDER), settings=attacker.settings(),
                    template_sha256=sha256(attacker.TEMPLATE.encode()).hexdigest(),
                    max_attempts=3, project_revision=revision, dtype="torch.float16")
    require(all(cfg[k] == v for k,v in expected.items()), "Unexpected Kaggle configuration")
    require(re.fullmatch("[a-f0-9]{40}", cfg["model_revision"] or "") and
            cfg["model_revision"] == cfg["tokenizer_revision"], "Missing or inconsistent HF revision")
    require(cfg["run_id"] == "hf-"+digest({k:v for k,v in cfg.items() if k != "run_id"})[:16],
            "Inconsistent run ID")
    rows = generation.read_records(folder/"hf.jsonl")
    require(rows, "Missing generation journal")
    for i, row in enumerate(rows):
        audit_row(row, cfg, i)
    return select(rows, excluded, target, "B-Sw")
