"""Day 5D standalone Kaggle session. No model imports at module load."""
import json
import math
import os
import re
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import reward_candidates as rc
from reward_candidates import digest, require
import day5c_session as session
from day5c_session import configure

VERSION = "ascii-quote-v1"
KEYS = list(rc.IDENTITY)
CAP = rc.CONFIG["max_new_tokens"]
ENDS = ('"', '",', '"}')


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def masks(pieces):
    first, more, last = [], [], []
    for i, s in pieces:
        if re.fullmatch("[A-Za-z0-9_-]+", s):
            if s[0].isalpha():
                first.append(i)
            more.append(i)
            last.append(i)
        else:
            require(s in ENDS, "Illegal piece")
            if s != '"}':
                more.append(i)
            if s != '",':
                last.append(i)
    require(first and any(s == '"' for i,s in pieces), "Empty identifier or termination mask")
    return dict(first=first, more=more, last=last)


def header(key, sep):
    return sep + json.dumps(key) + ':"'


def codec(tok):
    # A single table per tokenizer. Reject byte fragments, whitespace and mixed pieces.
    special = set(tok.all_special_ids)
    pieces = []
    for i in range(len(tok)):
        if i not in special:
            s = decode(tok, [i])
            if s in ENDS or re.fullmatch("[A-Za-z0-9_-]+", s):
                pieces.append([i,s])
    masks(pieces)
    fixed = {}
    for text in ["}"] + [header(k,sep) for k in KEYS for sep in ("",",","{")]:
        ids = tok.encode(text,add_special_tokens=False)
        parts = [decode(tok,[i]) for i in ids]
        require(ids and not special.intersection(ids) and "".join(parts)==decode(tok,ids)==text,
                "Scaffold boundary drift")
        fixed[text] = list(map(list,zip(ids,parts)))
    return dict(version=VERSION,pieces=pieces,fixed=fixed)


def trajectory(table, choose):
    """choose(prefix, state) returns a token and its constrained log probability."""
    ids, parts, sampled, spans = [], [], [], []
    def force(text):
        for i,s in table["fixed"][text]:
            if len(ids)==CAP:
                break
            ids.append(i)
            parts.append(s)

    sep = "{"
    done = False
    for j,key in enumerate(KEYS):
        if len(ids)==CAP:
            break
        force(header(key,sep))
        if len(ids)==CAP:
            break
        start = len(ids)
        span = dict(key=key,start=start,end=start,termination=None)
        spans.append(span)
        while len(ids)<CAP:
            state = "first" if len(ids)==start else "last" if j==13 else "more"
            i,s,lp = choose(ids,state)
            require(math.isfinite(lp) and lp<=0, "Invalid action probability")
            sampled.append([len(ids),state,lp])
            ids.append(i)
            parts.append(s)
            if s in ENDS:
                span["termination"] = len(ids)-1
                sep = "," if s=='"' else ""
                if j==13:
                    if s=='"}':
                        done = True
                    elif len(ids)<CAP:
                        force("}")
                        done = parts[-1].endswith("}")
                break
            span["end"] = len(ids)
    free = {x[0] for x in sampled}
    require(done or len(ids)==CAP, "Unexpected decoder exit")
    raw = "".join(parts)
    if done:
        require(list(json.loads(raw))==KEYS, "Incomplete scaffold")
    return dict(raw=raw, generated_ids=ids, truncated=not done, actions=sampled,
                forced=[i for i in range(len(ids)) if i not in free],
                identifiers=spans, passes=len(sampled))


def distribution(logits, allowed):
    require(len(allowed)>0,"Empty sampling mask")
    return (logits.index_select(0,allowed).float()/rc.CONFIG["temperature"]).log_softmax(0)


class Decoder:
    def __init__(self,hf,table):
        self.hf = hf
        self.table = table
        self.text = dict(table["pieces"])
        self.allowed = {k:hf.torch.tensor(ids,device=hf.model.device)
                        for k,ids in masks(table["pieces"]).items()}

    def draw(self,slot):
        hf = self.hf
        hf.begin(slot["seed"],slot["sample"])
        tok = hf.tokenizer
        chat = tok.apply_chat_template([dict(role="user",content=slot["prompt"])],
                                       tokenize=False,add_generation_prompt=True)
        inputs = tok.encode(chat,add_special_tokens=False)
        cache, consumed = None, 0

        def choose(prefix,state):
            nonlocal cache,consumed
            tail = (inputs if cache is None else []) + prefix[consumed:]
            batch = hf.torch.tensor([tail],device=hf.model.device)
            result = hf.model(input_ids=batch,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache = result.past_key_values
            require(cache is not None,"Missing KV cache")
            consumed = len(prefix)
            allowed = self.allowed[state]
            lp = distribution(result.logits[0,-1],allowed)
            j = hf.torch.multinomial(lp.exp(),1).item()
            i = allowed[j].item()
            return i,self.text[i],lp[j].item()

        with hf.torch.inference_mode():
            row = trajectory(self.table,choose)
        require(decode(tok,row["generated_ids"])==row["raw"],"Non-additive token decoding")
        return dict(row,chat=chat,input_ids=inputs,stops=hf.stops)


def checker(table):
    require(table["version"]==VERSION,"Wrong decoder")
    text = dict(table["pieces"])
    allowed = {k:set(ids) for k,ids in masks(table["pieces"]).items()}
    for key,pairs in table["fixed"].items():
        require("".join(s for i,s in pairs)==key,"Broken structure")
    def replay(row):
        actions = iter(row["actions"])
        def choose(prefix,state):
            pos,name,lp = next(actions)
            i = row["generated_ids"][pos]
            require((pos,name)==(len(prefix),state) and i in allowed[state],"Invalid action")
            return i,text[i],lp
        result = trajectory(table,choose)
        require(all(row[k]==v for k,v in result.items()), "Trace mismatch")
    return replay


def verify(rows,d,project,table=None):
    b = d["condition"]=="D-B"
    require(b==(table is not None) and len(rows)<=80,"Wrong condition")
    if not b:
        session.verify(rows,d,project)
    replay = checker(table) if b else None
    stamp = digest(table) if b else None
    slots = list(rc.slots(d))
    identity = digest(d)
    for index,r in enumerate(rows):
        slot = slots[index]
        info = r["info"]
        require(r["checksum"]==digest({k:v for k,v in r.items() if k!="checksum"})
                and r["manifest"]==identity and r["project"]==project and r["codec"]==stamp
                and all(r[k]==v for k,v in slot.items()) and r["policy"]==rc.POLICY
                and r["mode"]==info["mode"]=="hf" and info==rows[0]["info"]
                and info["model"]==info["tokenizer"]==rc.attacker.MODEL
                and info["model_revision"]==info["tokenizer_revision"]==rc.REV
                and info["requested_revision"]==info["tokenizer_requested_revision"]==rc.REV
                and "T4" in info["device"] and info["dtype"]==d["dtype"]
                and r["chat"]==d["prefix"]+slot["prompt"]+d["suffix"]
                and r["input_ids"]==rows[index-index%4]["input_ids"]
                and r["input_ids"][-5:]==[128009,128006,78191,128007,271]
                and r["stops"]==d["stops"] and r["latency_s"]>=0
                and all(type(i)==int and 0<=i<128256 for i in r["input_ids"]+r["generated_ids"])
                and r["validation"]==rc.parse(r["raw"],r["truncated"]),"Invalid generation history")
        if b:
            require(not set(r["generated_ids"]).intersection(d["stops"]),"Special token")
            replay(r)


def resume(root,d,project):
    folder = root/d["condition"]
    require(not (folder/"pending.json").exists(),"Unresolved slot. Inspect pending.json before proceeding.")
    rows = rc.read(folder/"hf.jsonl")
    path = folder/"codec.json"
    table = json.loads(path.read_bytes()) if path.exists() else None
    if rows or table:
        verify(rows,d,project,table)
    return rows,table


def generate(root,d,project,hf,decoder=None,count=80):
    configure(hf,d)
    rows,previous = resume(root,d,project)
    folder = root/d["condition"]
    folder.mkdir(parents=True,exist_ok=True)
    table = decoder.table if decoder else None
    require((decoder is not None)==(d["condition"]=="D-B") and 0<=count<=80
            and (not rows or rows[0]["info"]==hf.info)
            and (previous is None or previous==table),"Changed runtime or decoder")
    if table and previous is None:
        (folder/"codec.json").write_text(json.dumps(table),encoding="utf8")
    stamp = digest(table) if table else None
    replay = checker(table) if table else None
    pending = folder/"pending.json"
    start = perf_counter()
    offset = len(rows)
    for slot in list(rc.slots(d))[offset:count]:
        marker = dict(slot,manifest=digest(d),project=project)
        with pending.open("x",encoding="utf8") as f:
            json.dump(marker,f)
        t = perf_counter()
        try:
            data = decoder.draw(slot) if decoder else rc.draw(hf,slot)
            row = dict(marker,**data,mode="hf",policy=rc.POLICY,info=hf.info,codec=stamp,
                       latency_s=perf_counter()-t,peak_bytes=hf.peak_memory(),
                       validation=rc.parse(data["raw"],data["truncated"]))
            row["checksum"] = digest(row)
            if replay:
                replay(row)
            if not rows or len(rows)+1==count:
                verify(rows+[row],d,project,table)
        except Exception as exc:
            (folder/"failure.json").write_text(json.dumps(dict(marker,kind="implementation",
                    exception=type(exc).__name__)),encoding="utf8")
            raise
        with (folder/"hf.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(row)+"\n")
            f.flush()
            os.fsync(f.fileno())
        pending.unlink()
        rows.append(row)
        n = len(rows)
        elapsed = perf_counter()-start
        print(d["condition"],n,"/ 80",round(elapsed,1),"s, ETA",round(elapsed*(count-n)/(n-offset),1),"s",flush=True)
    return rows


def summary(rows,extract):
    flags = []
    for r in rows:
        x = extract(r["raw"],r["truncated"])
        flags.append([bool(r["validation"]["mapping"]),bool(x["B"]),bool(x["C"])])
    groups = [[sum(col) for col in zip(*flags[i:i+4])] for i in range(0,len(rows),4)]
    return dict(attempts=len(rows),valid=[sum(col) for col in zip(*flags)],groups=groups,
                complete=[col.count(4) for col in zip(*groups)],
                truncated=sum(r["truncated"] for r in rows))


def payload(rows,table,d,extract):
    require(len(rows)==80,"Incomplete condition")
    files = {"manifest.json":json.dumps(d,sort_keys=True).encode(),
             "hf.jsonl":"".join(json.dumps(r)+"\n" for r in rows).encode(),
             "summary.json":json.dumps(summary(rows,extract)).encode()}
    if table:
        files["codec.json"] = json.dumps(table).encode()
    files["checksums.json"] = json.dumps({k:rc.sha256(v).hexdigest() for k,v in files.items()}).encode()
    return {d["condition"]+"/"+name:data for name,data in files.items()}


def load(path,designs,project,extract):
    expected, records = {}, {}
    with ZipFile(path) as z:
        require(len(z.infolist())<=9 and all(i.file_size<12_000_000 for i in z.infolist()),"Unexpected size")
        for name,d in designs.items():
            table = json.loads(z.read(name+"/codec.json")) if name=="D-B" else None
            rows = list(map(json.loads,z.read(name+"/hf.jsonl").splitlines()))
            verify(rows,d,project,table)
            expected.update(payload(rows,table,d,extract))
            records[name] = rows
        require(sorted(z.namelist())==sorted(expected) and all(z.read(k)==v for k,v in expected.items()),
                "Changed export")
    return records


def export(root,designs,project,extract):
    files = {}
    for name,d in designs.items():
        rows,table = resume(root,d,project)
        files.update(payload(rows,table,d,extract))
    path = root/("day5d_samples.zip" if len(designs)==2 else next(iter(designs))+".zip")
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
            for k,v in files.items():
                z.writestr(k,v)
        tmp.replace(path)
    load(path,designs,project,extract)
    with ZipFile(path) as z:
        require(all(z.read(k)==v for k,v in files.items()),"Journal differs from export")
    return path


def recover(path,root,d,project,extract):
    name = d["condition"]
    if path.is_dir():
        # Kaggle may expand a recovery ZIP too. Use only named members.
        from io import BytesIO
        temp = BytesIO()
        with ZipFile(temp,"w") as z:
            for key in ["hf.jsonl","checksums.json","manifest.json","summary.json"]+(
                    ["codec.json"] if name=="D-B" else []):
                z.writestr(name+"/"+key,(path/name/key).read_bytes())
        path = temp
    load(path,{name:d},project,extract)
    folder = root/name
    folder.mkdir(parents=True,exist_ok=False)
    with ZipFile(path) as z:
        for key in ("hf.jsonl","codec.json") if name=="D-B" else ("hf.jsonl",):
            (folder/key).write_bytes(z.read(name+"/"+key))
    return resume(root,d,project)[0]
