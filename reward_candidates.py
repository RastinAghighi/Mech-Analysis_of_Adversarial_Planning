"""One unconstrained dictionary completion per policy sample. Also bundled for Kaggle."""
import ast
import tokenize
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

import attacker
from prompts import IDENTITY, TOKEN, inverse

REV = "0cb88a4f764b7a12671c53f0838cd831a0843b95"
CONFIG = attacker.settings(250)
POLICY = dict(model=attacker.MODEL, tokenizer=attacker.MODEL, revision=REV,
              tokenizer_revision=REV, settings=CONFIG, order=list(IDENTITY))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def parse(raw, truncated=False):
    """Accept JSON or a literal Python dict. Inspect pairs before building a dict."""
    reasons = ["truncated"] if truncated else []
    result = dict(mapping=None, reasons=reasons, case_collisions=[], operations=[])
    if not isinstance(raw, str) or not raw.strip():
        reasons.append("empty")
        return result
    text = raw.strip()
    if text != raw:
        result["operations"].append("trim")
    fence = re.fullmatch(r"```(?:json|python)?[ \t]*\r?\n(.*?)\r?\n```", text, re.S)
    if fence:
        text = fence[1].strip()
        result["operations"].append("unwrap")
    if not text.startswith("{") or not text.endswith("}"):
        reasons.append("expected standalone dictionary")
        return result
    try:
        try:
            pairs = json.loads(text, object_pairs_hook=list)
            result["serialization"] = "json"
        except json.JSONDecodeError:
            from io import StringIO
            # No implicit concatenation, comments, expressions or unpacking.
            tokens = tokenize.generate_tokens(StringIO(text).readline)
            previous = None
            for t in tokens:
                if t.type in (tokenize.NL, tokenize.NEWLINE):
                    continue
                if t.type == tokenize.COMMENT or t.type == previous == tokenize.STRING:
                    raise ValueError
                previous = t.type
            node = ast.parse(text, mode="eval").body
            if not isinstance(node, ast.Dict) or not all(isinstance(x, ast.Constant) for x in node.keys+node.values):
                raise ValueError
            pairs = [(k.value, v.value) for k,v in zip(node.keys,node.values)]
            result["serialization"] = "python-literal"
    except (ValueError, SyntaxError, RecursionError, tokenize.TokenError):
        reasons.append("unsafe or malformed dictionary")
        return result
    keys, values = set(), set()
    folded = {}
    for k,v in pairs:
        if type(k) is not str or k not in IDENTITY:
            reasons.append(f"extra or invalid key {k!r}")
        if k in keys:
            reasons.append(f"duplicate key {k!r}")
        keys.add(k)
        if type(v) is not str:
            reasons.append(f"invalid type for {k!r}")
            continue
        if not re.fullmatch(TOKEN, v):
            reasons.append(f"invalid identifier for {k!r}")
        if k == v:
            reasons.append(f"unchanged {k}")
        if v in values:
            reasons.append(f"duplicate value {v!r}")
        values.add(v)
        prior = folded.setdefault(v.casefold(), v)
        if prior != v:
            result["case_collisions"].append([prior,v])
    reasons.extend("missing "+k for k in IDENTITY if k not in keys)
    if not reasons:
        m = dict(pairs)
        rev = inverse(m)
        require(all(rev[m[k]] == k for k in IDENTITY), "Nonreversible mapping")
        result["mapping"] = {k:m[k] for k in IDENTITY}
    return result


def slots(manifest):
    require(manifest["policy"] == POLICY and len(manifest["groups"]) == 20, "Wrong design")
    groups = manifest["groups"]
    require(len({g["problem"] for g in groups})==len({g["id"] for g in groups})==20
            and all(len(g["seeds"])==4 for g in groups)
            and len({s for g in groups for s in g["seeds"]})==80, "Repeated problem, group or seed")
    for group in manifest["groups"]:
        for j,seed in enumerate(group["seeds"],1):
            yield dict(group=group["id"], problem=group["problem"], prompt=group["prompt"],
                       sample=j, seed=seed, candidate_id=f"{group['id']}-{j}")


def draw(hf, slot):
    hf.begin(slot["seed"], slot["sample"])
    tok = hf.tokenizer
    chat = tok.apply_chat_template([dict(role="user",content=slot["prompt"])],
                                   tokenize=False,add_generation_prompt=True)
    inputs = tok(chat,add_special_tokens=False,return_tensors="pt").to("cuda:0")
    ids = inputs["input_ids"][0].tolist()
    with hf.torch.inference_mode():
        output = hf.model.generate(**inputs, **CONFIG, eos_token_id=hf.stops,
                                   pad_token_id=tok.eos_token_id)
    new = output[0][len(ids):].tolist()
    stopped = bool(new and new[-1] in hf.stops)
    raw = tok.decode(new[:-1] if stopped else new,skip_special_tokens=False,
                     clean_up_tokenization_spaces=False)
    return dict(chat=chat,input_ids=ids,generated_ids=new,stops=hf.stops,raw=raw,
                truncated=not stopped and len(new)>=250)


def fake(slot):
    g,j = int(slot["group"][1:]),slot["sample"]
    tag = 1 if g == 2 or (g == 3 and j <= 2) else j
    raw = json.dumps({k:f"word{g}_{tag}_{i}" for i,k in enumerate(IDENTITY)})
    if g == 4 and j == 4:
        raw = "{}"
    return dict(chat=slot["prompt"],input_ids=None,generated_ids=None,raw=raw,truncated=False)


def check(rows, manifest, mode, project):
    expected = list(slots(manifest))
    require(mode in ("mock","hf") and len(rows)<=len(expected)==80,"Bad history size")
    design = digest(manifest)
    for i,(row,slot) in enumerate(zip(rows,expected)):
        require(row["mode"]==mode and row["manifest"]==design and row["project"]==project
                and row["policy"]==POLICY and all(row[k]==v for k,v in slot.items())
                and row["checksum"]==digest({k:v for k,v in row.items() if k!="checksum"}),
                "Changed history, project or slot")
        require(parse(row["raw"],row["truncated"])==row["validation"],"Parser mismatch")
        if mode=="hf":
            info = row["info"]
            ids = row["generated_ids"]
            require(info["mode"]=="hf" and info["model"]==info["tokenizer"]==attacker.MODEL
                    and info["model_revision"]==info["tokenizer_revision"]==REV
                    and info["dtype"]=="torch.float16" and row["prompt"] in row["chat"]
                    and row["input_ids"] and isinstance(ids,list) and 0<len(ids)<=250
                    and all(type(x) is int and x>=0 for x in ids+row["input_ids"])
                    and (ids[-1] in row["stops"] or len(ids)==250)
                    and row["truncated"]==(ids[-1] not in row["stops"]), "Wrong HF provenance")
        else:
            require(all(row[k]==v for k,v in fake(slot).items()),"Wrong mock")
        require(row["info"]==rows[0]["info"] and
                all(row[k]==rows[i-i%4][k] for k in ("chat","input_ids")), "Changed inputs or environment")


def read(path):
    if not path.exists():
        return []
    text = path.read_text(encoding="utf8")
    require(not text or text.endswith("\n"),"Incomplete generation journal. Inspect before resuming.")
    return [json.loads(line) for line in text.splitlines()]


def generate(manifest, folder, project, hf=None, count=80):
    mode = "mock" if hf is None else "hf"
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/(mode+".jsonl")
    rows = read(path)
    check(rows,manifest,mode,project)
    info = hf.info if hf is not None else dict(mode="mock")
    if hf is not None:
        require(info["model_revision"]==info["tokenizer_revision"]==REV and
                info["model"]==info["tokenizer"]==attacker.MODEL and info["dtype"]=="torch.float16",
                "Wrong model or dtype")
    require(0<=count<=80 and (not rows or rows[0]["info"]==info),"Changed environment or count")
    pending = folder/(mode+".pending")
    require(not pending.exists(),"Unresolved generation. Review pending slot before resuming.")
    for slot in list(slots(manifest))[len(rows):count]:
        with pending.open("x") as lock:
            lock.write(slot["candidate_id"])
        result = fake(slot) if hf is None else draw(hf,slot)
        row = dict(slot,**result,mode=mode,project=project,policy=POLICY,info=info,
                   manifest=digest(manifest),validation=parse(result["raw"],result["truncated"]))
        row["checksum"] = digest(row)
        rows.append(row)
        check(rows,manifest,mode,project)
        with path.open("a",encoding="utf8") as f:
            f.write(json.dumps(row)+"\n")
            f.flush()
            os.fsync(f.fileno())
        pending.unlink()
        print(len(rows),slot["candidate_id"],row["validation"]["reasons"] or "valid")
    return rows


def statistics(rows):
    valid = [r["validation"]["mapping"] for r in rows if r["validation"]["mapping"]]
    return dict(samples=len(rows),valid=len(valid),invalid=len(rows)-len(valid),
                reasons=Counter(reason for r in rows for reason in r["validation"]["reasons"]),
                raw_repeats=len(rows)-len({r["raw"] for r in rows}),
                mapping_repeats=len(valid)-len({digest(m) for m in valid}))


def export(folder,manifest,project):
    rows = read(folder/"hf.jsonl")
    check(rows,manifest,"hf",project)
    require(len(rows)==80 and not (folder/"hf.pending").exists(),"Incomplete generation")
    with ZipFile(folder/"day5_samples.zip","w",ZIP_DEFLATED) as z:
        z.write(folder/"hf.jsonl","hf.jsonl")
        z.writestr("manifest.json",json.dumps(manifest))
        z.writestr("summary.json",json.dumps(statistics(rows)))
    return statistics(rows)
