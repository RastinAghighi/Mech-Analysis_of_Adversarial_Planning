"""Day 5C generation checks shared between Kaggle and the offline importer."""
from functools import partial
import json
from zipfile import ZipFile, ZIP_DEFLATED

import reward_candidates as rc
from reward_candidates import require


def configure(hf, design):
    require(hf.stops == design["stops"] and hf.info["dtype"] == design["dtype"]
            and hf.info["model_revision"] == hf.info["tokenizer_revision"] == rc.REV,
            "Unexpected model, precision or stop IDs")
    # Freeze the date that the original chat template otherwise sets dynamically.
    tok = hf.tokenizer
    tok.apply_chat_template = partial(tok.apply_chat_template, date_string=design["date"])
    for g in design["groups"]:
        chat = tok.apply_chat_template([dict(role="user", content=g["prompt"])],
                                       tokenize=False, add_generation_prompt=True)
        require(chat == design["prefix"] + g["prompt"] + design["suffix"], "Chat template drift")


def verify(rows, design, project, complete=False):
    rc.check(rows, design, "hf", project)
    require(not complete or len(rows) == 80, "Expected all 80 frozen slots")
    for row in rows:
        ids = row["generated_ids"]
        info = row["info"]
        require(row["chat"] == design["prefix"] + row["prompt"] + design["suffix"]
                and row["input_ids"][-5:] == [128009,128006,78191,128007,271]
                and row["stops"] == design["stops"]
                and not set(ids[:-1]).intersection(row["stops"])
                and all(i < 128256 for i in ids + row["input_ids"])
                and "T4" in info["device"] and info["dtype"] == design["dtype"]
                and info["requested_revision"] == info["tokenizer_requested_revision"] == rc.REV,
                "Unexpected chat, environment or token history")


def resume(folder, design, project):
    require(not (folder/"hf.pending").exists(), "Interrupted slot. Review hf.pending before resuming.")
    rows = rc.read(folder/"hf.jsonl")
    verify(rows, design, project)
    return rows


def export(folder, design, project):
    rows = resume(folder, design, project)
    require(len(rows) == 80, "Incomplete generation")
    archive = folder/"day5c_samples.zip"
    payload = {"hf.jsonl":(folder/"hf.jsonl").read_bytes(),
               "manifest.json":json.dumps(design).encode(),
               "summary.json":json.dumps(rc.statistics(rows)).encode()}
    if not archive.exists():
        temp = archive.with_suffix(".tmp")
        with ZipFile(temp, "w", ZIP_DEFLATED) as z:
            for name, data in payload.items():
                z.writestr(name, data)
        temp.replace(archive)
    with ZipFile(archive) as z:
        require(sorted(z.namelist()) == sorted(payload) and
                all(z.read(k) == data for k,data in payload.items()), "Export mismatch")
    return archive
