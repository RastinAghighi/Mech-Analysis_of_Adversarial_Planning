"""Day 5B. Read-only policy comparison on the pinned whole-vocabulary generations."""
import ast
from collections import Counter
import csv
from hashlib import sha256
import json
import re
from statistics import mean, median
from io import StringIO
from zipfile import ZipFile

import reward_candidates as rc
import reward_pilot as rp
from reward_candidates import require, digest

BASE = rp.ra.OUT
OUT = BASE.parent/"day5b"
PROJECT = "0e00b9a2d93c44bdb84bd987096aa0bd8615f160fa697014813e8f8476166038"
DESIGN = "c1442000ea1620c5886fcc784af2c44bd1e32b2f0cd79a52b61d6f55b24f8daa"
ARCHIVE = "0e2b8ec142b31df2e68ed839326e7bb97778e0afaa6cda4f93bef14f6a2ff775"
POLICIES = ("strict-v1","extract-only-v1","key-normalized-v1")
ALIAS = {"pick_up":"pick-up","put_down":"put-down"}
FLAGS = ("already_valid leading trailing surrounding markdown aliases missing extra duplicate_key "
         "duplicate_value unchanged invalid_identifier nested incorrect_schema multiple incomplete truncated other").split()


def unpack(path):
    with ZipFile(path) as z:
        require(sorted(z.namelist())==["hf.jsonl","manifest.json","summary.json"] and
                all(i.file_size<2_000_000 for i in z.infolist()),"Unexpected sample archive")
        return {name:z.read(name) for name in z.namelist()}


def write(path, content):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        require(path.read_bytes()==content,f"Refusing to overwrite different output {path}")
    else:
        with path.open("xb") as f:
            f.write(content)


def load(target=None):
    path = BASE/"day5_samples.zip"
    require(sha256(path.read_bytes()).hexdigest()==ARCHIVE,"Archive changed")
    files = unpack(path)
    design = json.loads(files["manifest.json"])
    require(digest(design)==DESIGN and design==rp.ra.design()==json.loads((BASE/"manifest.json").read_bytes()),
            "Manifest mismatch")
    require(sha256((BASE/"day5_project.zip").read_bytes()).hexdigest()==PROJECT,"Bundle mismatch")
    with ZipFile(BASE/"day5_project.zip") as z:
        require(json.loads(z.read("manifest.json"))==design,"Bundled design changed")
    require(files["hf.jsonl"].endswith(b"\n"),"Incomplete journal")
    rows = [json.loads(line) for line in files["hf.jsonl"].splitlines()]
    rc.check(rows,design,"hf",PROJECT)
    require(len(rows)==len({r["candidate_id"] for r in rows})==80 and
            rc.statistics(rows)==json.loads(files["summary.json"]),"History mismatch")
    for r in rows:
        ids = r["generated_ids"]
        suffix = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        require(r["chat"].endswith("<|start_header_id|>user<|end_header_id|>\n\n"+r["prompt"]+suffix)
                and r["input_ids"][-5:]==[128009,128006,78191,128007,271]
                and r["stops"]==[128009,128001] and not set(ids[:-1]).intersection(r["stops"])
                and all(x<128256 for x in ids+r["input_ids"]),"Unexpected chat or termination")
    if target:
        for name,data in files.items():
            write(target/name,data)
        require(rc.read(target/"hf.jsonl")==rows,"Changed imported samples")
    return design,rows


def spans(text):
    """End offsets are exclusive. Never descend into an object to salvage a submapping."""
    found = []
    depth = brackets = 0
    quote = None
    escaped = bad = False
    for i,ch in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif ch=="\\":
                escaped = True
            elif ch==quote:
                quote = None
            continue
        if ch in ("'",'"') and (depth or not i or not text[i-1].isalnum()):
            quote = ch
        elif not depth and ch in "[(":
            brackets += 1
        elif not depth and ch in "])":
            brackets = max(0,brackets-1)
        elif ch=="{":
            if not depth:
                bad |= bool(brackets)
                start = i
            depth += 1
        elif ch=="}":
            if depth==0:
                bad = True
            else:
                depth -= 1
                if depth==0:
                    found.append((start,i+1))
    return found, bool(depth), bad or (quote is not None and not depth)


class Pairs(list):
    """JSON object retaining duplicates and distinct from JSON arrays."""


def pairs(text):
    try:
        return json.loads(text,object_pairs_hook=Pairs)
    except json.JSONDecodeError:
        node = ast.parse(text,mode="eval").body
        if not isinstance(node,ast.Dict):
            raise ValueError
        if any(isinstance(v,ast.Dict) for v in node.values):
            return Pairs([("",Pairs())])
        if not all(isinstance(x,ast.Constant) for x in node.keys+node.values):
            raise ValueError
        return Pairs((k.value,v.value) for k,v in zip(node.keys,node.values))


def extract(raw,truncated=False):
    found,unfinished,bad = spans(raw)
    flags = set()
    if "```" in raw:
        flags.add("markdown")
    if truncated:
        flags.add("truncated")
    if unfinished:
        flags.add("incomplete")
    if len(found)>1:
        flags.add("multiple")
    if re.search(r"""["'](?:pick_up|put_down)["']\s*:""",raw):
        flags.add("aliases")
    result = dict(flags=flags,first_end=found[0][1] if found else None,objects=len(found),
                  B=None,C=None,valid_before_cap=False,normalized_before_cap=False,
                  details=[],missing_keys=[],extra_keys=[],complete_object=False,prose=None)
    if len(found)!=1 or unfinished or bad:
        if len(found)>1 or bad or not found and not unfinished:
            flags.add("incorrect_schema")
        return result
    start,end = found[0]
    before,after = raw[:start].strip(),raw[end:].strip()
    # Arrays and function-call wrappers are not prose.
    if before.endswith(("[","(","=")) or after.startswith(("]",")","[","(","+","|")):
        flags.add("incorrect_schema")
        return result
    before = re.sub(r"```[\w+.-]*\s*$","",before).strip()
    after = re.sub(r"^\s*```","",after).strip()
    result["prose"] = ("surrounding" if before and after else "leading" if before else
                       "trailing" if after else "none")
    obj = raw[start:end]
    check = rc.parse(obj)
    result["details"] = check["reasons"]
    try:
        items = pairs(obj)
    except (SyntaxError,ValueError,RecursionError):
        flags.add("incorrect_schema")
        return result
    result["complete_object"] = True
    if any(isinstance(v,Pairs) for _,v in items):
        flags.update(["nested","incorrect_schema"])
    if not check.get("serialization") or any(type(k)!=str or type(v)!=str for k,v in items):
        flags.add("incorrect_schema")
        return result
    keys = [k for k,v in items]
    result["missing_keys"] = [k for k in rc.IDENTITY if k not in keys]
    result["extra_keys"] = [k for k in keys if k not in rc.IDENTITY]
    if result["missing_keys"]:
        flags.add("missing")
    if result["extra_keys"]:
        flags.add("extra")
    for prefix,flag in [("duplicate key","duplicate_key"),("duplicate value","duplicate_value"),
                        ("unchanged","unchanged"),("invalid identifier","invalid_identifier")]:
        if any(reason.startswith(prefix) for reason in check["reasons"]):
            flags.add(flag)
    mapping = check["mapping"]
    if mapping and (before or after):
        flags.add(result["prose"])
    normalized = [(ALIAS.get(k,k),v) for k,v in items]
    # Require a one-to-one key translation before any dictionary construction.
    alias_map = None
    if len({k for k,v in normalized})==len(items):
        alias_map = rc.parse(json.dumps(dict(normalized)))["mapping"]
    if truncated:
        result.update(valid_before_cap=mapping is not None,normalized_before_cap=alias_map is not None)
    else:
        result.update(B=mapping,C=alias_map)
    return result


def classify(r):
    data = extract(r["raw"],r["truncated"])
    flags = data["flags"]
    strict = r["validation"]["mapping"]
    if strict:
        flags.add("already_valid")
        require(strict==data["B"],"Strict mapping lost")
    require(not data["B"] or data["B"]==data["C"],"Changed values")
    if strict:
        primary = "already_valid"
    elif r["truncated"]:
        primary = "truncated"
    elif data["B"]:
        primary = "format_only"
    elif data["C"]:
        primary = "alias_only"
    else:
        primary = next((f for f in ("multiple","incomplete","nested","incorrect_schema","duplicate_key",
                                    "extra","missing","duplicate_value","unchanged","invalid_identifier")
                        if f in flags),"other")
        if primary=="other":
            flags.add(primary)
    # Corpus-specific boundary proxy. The raw character offset is authoritative.
    ids = r["generated_ids"]
    marker = None
    if data["complete_object"] and r["raw"][data["first_end"]:].startswith("\n```") and ids.count(534)==1:
        marker = ids.index(534)+1
    elif data["complete_object"] and r["raw"].endswith("}") and ids[-2:]==[92,128009]:
        marker = len(ids)-1
    data.update(id=r["candidate_id"],group=r["group"],problem=r["problem"],A=strict,
                end_token_proxy=marker,
                primary=primary,tokens=len(r["generated_ids"]),strict_reasons=r["validation"]["reasons"],
                stop=None if r["truncated"] else r["generated_ids"][-1],flags=sorted(flags))
    return data


def summarize(samples):
    groups = {}
    for x in samples:
        groups.setdefault(x["group"],[]).append(x)
    require(len(groups)==20 and all([x["id"] for x in xs]==[f"{g}-{i}" for i in range(1,5)]
                                   for g,xs in groups.items()),"Missing or reordered sample")
    result = {}
    for k,policy in zip("ABC",POLICIES):
        ids = [digest(x[k]) for x in samples if x[k]]
        counts = {g:sum(bool(x[k]) for x in xs) for g,xs in groups.items()}
        result[policy] = dict(valid=len(ids),rate=len(ids)/80,unique=len(set(ids)),
                              repeats=len(ids)-len(set(ids)),duplicate_rate=rp.ra.ratio(len(ids)-len(set(ids)),len(ids)),
                              groups=counts,histogram=[list(counts.values()).count(i) for i in range(5)],
                              complete=sum(n==4 for n in counts.values()),potential_requests=20+len(ids),
                              recovered=[x["id"] for x in samples if x[k] and not x["A"]])
    lengths = [x["tokens"] for x in samples]
    intervals = {}
    for lo,hi in [(1,124),(125,149),(150,174),(175,199),(200,224),(225,249),(250,250)]:
        subset = [x for x in samples if lo<=x["tokens"]<=hi]
        intervals[f"{lo}-{hi}"] = [len(subset)]+[sum(bool(x[k]) for x in subset) for k in "ABC"]
    return dict(policies=result,primary=Counter(x["primary"] for x in samples),
                flags={f:sum(f in x["flags"] for x in samples) for f in FLAGS},
                tokens=dict(total=sum(lengths),minimum=min(lengths),mean=mean(lengths),median=median(lengths),
                            maximum=max(lengths),histogram=Counter(sorted(lengths)),bins_n_A_B_C=intervals),
                archive_sha256=ARCHIVE,project=PROJECT,manifest=DESIGN)


def save_json(path,value):
    write(path,(json.dumps(value,default=str,indent=2)+"\n").encode())


def run():
    design,rows = load(OUT/"import")
    samples = [classify(r) for r in rows]
    stats = summarize(samples)
    save_json(OUT/"summary.json",stats)
    save_json(OUT/"samples.json",samples)
    stream = StringIO()
    writer = csv.writer(stream)
    fields = "id group problem primary tokens stop objects complete_object first_end end_token_proxy valid_before_cap prose".split()
    writer.writerow(fields+list("ABC")+FLAGS+["strict_reasons","details"])
    for x in samples:
        writer.writerow([x[f] for f in fields]+[int(bool(x[k])) for k in "ABC"]+
                        [int(f in x["flags"]) for f in FLAGS]+[json.dumps(x[k]) for k in ("strict_reasons","details")])
    write(OUT/"samples.csv",stream.getvalue().encode())
    # Derived views are never passed to a generation importer or dispatcher.
    for k,policy in zip("ABC",POLICIES):
        view = [dict(r,extraction_policy=policy,validation=dict(mapping=x[k]))
                for r,x in zip(rows,samples)]
        for planner in rp.MODELS:
            selected = rp.jobs(planner,view)
            require(len(selected)==stats["policies"][policy]["potential_requests"],"Dispatch count changed")
            for stage,n in rp.STAGES.items():
                prefix = {g["id"] for g in design["groups"][:n]}
                jobs = [j for j in selected if j["group"] in prefix]
                projection = rp.forecast(planner,stage,design,jobs)
                projection.update(policy=policy,diagnostic_only=k!="A",archive=ARCHIVE,
                                  candidates=[j["candidate_id"] for j in jobs if j["sample"]])
                save_json(OUT/"dry"/policy/f"{planner}-{stage}.json",projection)
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    run()
