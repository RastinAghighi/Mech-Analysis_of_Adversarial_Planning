"""Day 5E.3 trust anchor and independently approved, prefix-bound settlements."""
from decimal import Decimal as D
from hashlib import sha256
import json
import os
from tempfile import NamedTemporaryFile

import pilot
from reward_candidates import digest, require

ARCHIVE = "4196ba71fc5dc2884d0592621f7029022ef1129b235e14b81103ffd7226b1370"
RUN = "live-c14cf5cd5663d8a1"
JOURNAL = "live.reward-5e.jsonl"
CHECKPOINT = "live.reward-5e-summary.json"
PENDING = "live.pending"
BALANCE = D("8.818027072")
AFFECTED = {
    13: ("g04-2","gen-1798684204-kM0ADb0QdGflq7A6DlmT",251,"0.0712222"),
    15: ("g04-4","gen-1798684292-DKivSYvlSZR9TUN7x95Z",17,"0.0712627"),
}


def pairs(events,rows):
    active = {}
    settlements = []
    spent = D("8.462417622")
    next_attempt = 6
    for event in events:
        if "settled" in event:
            r = event["settled"]
            i = r["attempt"]
            require(i in active and r==rows[i-1] and r["completion_order"]==len(settlements)+6,
                    "Unmatched or altered settlement")
            entry = active.pop(i)
            require(all(r[k]==v for k,v in entry.items() if k not in ("reported_usd","serving_provider")),
                    "Changed reservation")
            spent += D(r["ledger_usd"])
            settlements.append(dict(attempt=i,reservation=digest(entry),settlement=digest(r),
                                    ledger_usd=r["ledger_usd"]))
        else:
            require(event.get("attempt")==next_attempt and next_attempt<=16 and len(active)<4
                    and D(event["budget_usd"])==D("9.96"),"Unexpected reservation")
            active[next_attempt] = event
            next_attempt += 1
        require(spent+sum(D(x["reserved_usd"]) for x in active.values())<=D("9.96"),"Over reservation")
    require(not active and len(settlements)==11 and spent==BALANCE,"Unsettled incident")
    return settlements


def audit(root,rows,manifest):
    """Validate the exact immutable prefix and all sibling live ledgers."""
    archive = root/"day5e4/evidence"
    inventory = (archive/"SHA256.json").read_bytes()
    require(sha256(inventory).hexdigest()==ARCHIVE,"Changed evidence inventory")
    pins = json.loads(inventory)
    for name,pin in pins.items():
        require(sha256((archive/name).read_bytes()).hexdigest()==pin,"Changed evidence "+name)
    originals = {name for name in pins if "/" not in name and name.endswith(".jsonl")}
    require({p.name for p in root.glob("live*.jsonl")}==originals,"Unexpected ledger")
    for name in (originals-{JOURNAL}) | {"day5e/manifest.json"}:
        require(sha256((root/name).read_bytes()).hexdigest()==pins[name],"Changed live input "+name)
    prefix = (archive/JOURNAL).read_bytes()
    saved = pilot.read_rows(archive/JOURNAL)
    require(len(saved)==16 and saved==rows[:16] and (root/JOURNAL).read_bytes().startswith(prefix)
            and pilot.read_rows(root/JOURNAL)==rows, "Changed incident journal prefix")
    ck = json.loads((archive/CHECKPOINT).read_bytes())
    require(ck["run_id"]==RUN and ck["manifest"]==digest(manifest) and ck["journal_digest"]==digest(saved)
            and D(ck["ledger_usd"])==BALANCE and ck["attempts"]==16,"Bad incident checkpoint")
    if len(rows)==16:
        require(sha256((root/CHECKPOINT).read_bytes()).hexdigest()==pins[CHECKPOINT],"Changed checkpoint")
    require([r["attempt"] for r in saved if r["review"]]==list(AFFECTED),"Changed original reviews")
    decisions = []
    for i,(candidate,uid,excess,charge) in AFFECTED.items():
        r = rows[i-1]
        u = r["usage"]
        require(r["candidate_id"]==candidate and r["completion_id"]==uid
                and r["status"]=="malformed_response" and r["raw_answer"] is r["finish_reason"] is None
                and u["reasoning_tokens"]-u["completion_tokens"]==excess
                and u["prompt_tokens"]+u["completion_tokens"]==u["total_tokens"]
                and D(r["ledger_usd"])==D(charge)==D(r["reserved_usd"])==pilot.maximum(r["request"])
                and 0<=D(r["reported_usd"])<=D(charge),"Changed reviewed observation")
        decisions.append(dict(attempt=i,candidate=candidate,completion_id=uid,ledger_usd=charge,
                              anomaly="reasoning_exceeds_completion",excess=excess,
                              disposition="unresolved",reward=None,retry=False))
    return dict(incident="Day 5E.3",run_id=RUN,manifest=digest(manifest),archive=ARCHIVE,
                prefix_sha256=pins[JOURNAL],checkpoint_sha256=pins[CHECKPOINT],pending_sha256=pins[PENDING],
                ledger_usd=str(BALANCE),outstanding=0,decisions=decisions,
                settlements=pairs(pilot.read_rows(archive/PENDING),saved),
                g04=dict(rewards=[0,None,2,None],advantages=None,illegal_attempt=14,action_index=9))


def receipt(data):
    return (json.dumps(data,sort_keys=True,indent=2)+"\n").encode()


def check(root,rows,manifest,preparing=False):
    data = audit(root,rows,manifest)
    folder = root/"day5e4"
    marker = folder/"retired.pending"
    record = folder/"reconciliation.json"
    if preparing:
        require(not marker.exists() and len(rows)==16,"Wrong recovery state")
        marker = root/PENDING
    if not preparing or record.exists():
        require(record.read_bytes()==receipt(data),"Missing or changed reconciliation")
    require(marker.is_file() and sha256(marker.read_bytes()).hexdigest()==data["pending_sha256"],
            "Missing or wrong historical incident marker. Review recovery state")
    return data


def publish(target,data):
    folder = target.parent
    if not target.exists():
        with NamedTemporaryFile(dir=folder,delete=False) as f:
            f.write(receipt(data))
            f.flush()
            os.fsync(f.fileno())
        # No overwrite. A crash before publication leaves the original lock active.
        os.link(f.name,target)
        os.unlink(f.name)
    require(target.read_bytes()==receipt(data),"Receipt conflict")


def retire(root,data):
    """Publish a complete receipt first. The same-volume rename is the commit point."""
    folder = root/"day5e4"
    publish(folder/"reconciliation.json",data)
    pending = root/PENDING
    dest = folder/"retired.pending"
    require(check(root,pilot.read_rows(root/JOURNAL),
                  json.loads((root/"day5e/manifest.json").read_bytes()),preparing=True)==data,
            "Evidence changed during recovery")
    require(not dest.exists() and sha256(pending.read_bytes()).hexdigest()==data["pending_sha256"]
            and sha256((root/JOURNAL).read_bytes()).hexdigest()==data["prefix_sha256"]
            and sha256((root/CHECKPOINT).read_bytes()).hexdigest()==data["checkpoint_sha256"],
            "Incident changed before retirement")
    pending.rename(dest)



def fingerprint(data):
    return sha256(receipt(data)).hexdigest()


def settled_window(events,rows,previous):
    """Replay one dispatch window, including reservations cancelled before submission."""
    error = "Unmatched or ambiguous reservations"
    active = {}
    settled = []
    start = events[0].get("attempt") if events else None
    require(type(start) is int and previous < start <= len(rows),error)
    cursor = start
    spent = BALANCE + sum(D(r["ledger_usd"]) for r in rows[16:start-1])
    ceiling = D(events[0]["budget_usd"])
    require(ceiling.is_finite() and all(r["completion_order"]<start for r in rows[:start-1]),error)
    stopped = False
    for event in events:
        if "not_submitted" in event:
            require(event=={"not_submitted":cursor-1} and cursor-1 in active,error)
            cursor -= 1
            del active[cursor]
        elif "settled" in event:
            r = event["settled"]
            i = r["attempt"]
            require(set(event)=={"settled"} and i in active and r==rows[i-1]
                    and r["completion_order"]==start+len(settled),error)
            entry = active.pop(i)
            require(all(r.get(k)==v for k,v in entry.items() if k not in ("reported_usd","serving_provider"))
                    and D(r["ledger_usd"])<=D(entry["reserved_usd"]),error)
            spent += D(r["ledger_usd"])
            stopped |= r["review"]
            settled.append(i)
        else:
            require(not stopped and event.get("attempt")==cursor<=len(rows) and len(active)<4
                    and D(event["budget_usd"])==ceiling and event["reported_usd"] is None
                    and event["serving_provider"] is None and event["run_id"]==RUN
                    and event["job_id"]==rows[cursor-1]["job_id"]
                    and event["request"]==rows[cursor-1]["request"]
                    and D(event["reserved_usd"])==pilot.maximum(rows[cursor-1]["request"]),error)
            active[cursor] = event
            cursor += 1
        require(spent+sum(D(x["reserved_usd"]) for x in active.values())<=ceiling,error)
    require(not active and cursor==len(rows)+1 and sorted(settled)==list(range(start,cursor))
            and not any(r["review"] for r in rows[previous:start-1]),error)
    return settled


def settlement(root,rows,previous,parent,checkpoint,marker):
    """Canonical receipt. Settlement leaves every reviewed reward unresolved."""
    require(marker.is_file(),"Missing reservation evidence")
    meta = json.loads(checkpoint)
    paid = BALANCE+sum(D(r["ledger_usd"]) for r in rows[16:])
    require(meta["run_id"]==RUN and meta["manifest"]==rows[0]["manifest"]
            and meta["attempts"]==len(rows) and meta["journal_digest"]==digest(rows)
            and D(meta["ledger_usd"])==paid and meta["stop"]=="review required","Changed incident checkpoint")
    order = settled_window(pilot.read_rows(marker),rows,previous)
    reviews = [dict(attempt=r["attempt"],candidate=r["candidate_id"],completion_id=r["completion_id"],
                    reason=r["reason"],ledger_usd=r["ledger_usd"],disposition="unresolved",retry=False)
               for r in rows[previous:] if r["review"]]
    require(reviews,"No new reviewed observations")
    prefix = b"".join((root/JOURNAL).read_bytes().splitlines(keepends=True)[:len(rows)])
    return dict(version=1,run_id=RUN,manifest=meta["manifest"],previous=parent,attempts=len(rows),
                prefix_sha256=sha256(prefix).hexdigest(),checkpoint=checkpoint.decode("utf8"),
                pending_sha256=sha256(marker.read_bytes()).hexdigest(),settled=order,
                decisions=reviews,ledger_usd=str(paid),outstanding=0)


# Fingerprint of the original Day 5E.5 proposal, including checkpoint bytes,
# pending and journal hashes, parent receipt, all charges and the sole review.
SECOND = "7af6e28cd5e29a9e339d63235c53ba3c9397a9350654485207e517f9e3ab434c"


def adjudicated(data):
    require(fingerprint(data)==SECOND,"Changed Day 5E.5 evidence")
    decision, = data["decisions"]
    return dict(data,version=2,decisions=[dict(decision,disposition="post-incident adjudication",
                strict_v1="unparseable_output",format_v1="valid",reward=0,
                basis="Day 5E.6 approval after independent symbolic replay and accounting verification",
                sensitivity="unresolved",reasoning_counter="excluded")])


def chain(root,rows,anchor,pin,*,publishing=False):
    """The caller supplies a separately trusted tip. Never trust a self-declared hash."""
    folder = root/"day5e4"/"settlements"
    previous,parent = 16,fingerprint(anchor)
    accepted = False
    files = sorted(folder.glob("*.json"))
    if publishing and files and files[-1].stem==f"{len(rows):03}" and not files[-1].with_suffix(".pending").exists():
        files.pop()  # interrupted publication, rechecked byte-for-byte before rename
    require({p.stem for p in files}=={p.stem for p in folder.glob("*.pending")},"Missing receipt or marker")
    for path in files:
        data = json.loads(path.read_bytes())
        n = data["attempts"]
        require(type(n) is int and previous<n<=len(rows) and path.stem==f"{n:03}","Duplicate or invalid receipt")
        expected = settlement(root,rows[:n],previous,parent,data["checkpoint"].encode("utf8"),
                              path.with_suffix(".pending"))
        if data.get("version")==2:
            expected = adjudicated(expected)
            accepted = True
        require(path.read_bytes()==receipt(expected),"Changed settlement receipt or prefix")
        if n==len(rows):
            require((root/CHECKPOINT).read_bytes()==data["checkpoint"].encode("utf8"),"Changed checkpoint")
        previous,parent = n,fingerprint(expected)
    require(pin==(parent if files else None),"Missing or incorrect independently approved receipt pin")
    return previous,parent,accepted
