"""Replay recorded observations without dispatch, new charges or journal edits."""
from collections import Counter
import json

import base_swapper as base
from extraction import compare, STRICT, FORMAT
import openrouter_r1 as r1
import pilot


def observations():
    flash = list(pilot.jobs(8192, pilot.FLASH))
    cohort = r1.cohort()
    for experiment, jobs in [
        (None, list(pilot.jobs())),
        ("flash-8192", flash),
        (base.EXPERIMENT, list(base.build_jobs(flash, base.load_cohort()))),
        ("r1-8192", list(r1.jobs(pilot.problems(), cohort, 8192, r1.PROVIDER))),
    ]:
        stem = pilot.stem_for("live", experiment)
        rows = pilot.read_rows(pilot.RESULTS / f"{stem}.jsonl")
        run_id = pilot.identity("live", jobs, experiment)
        if not rows or len(rows) > len(jobs):
            raise ValueError(f"Missing or oversized journal {stem}")
        for i, (row, (problem, condition, body)) in enumerate(zip(rows, jobs), 1):
            expected = dict(run_id=run_id, attempt=i, mode="live", condition=condition,
                            model=body["model"], problem=problem.id, request=body)
            if condition in pilot.MAPPINGS:
                mapping = pilot.MAPPINGS[condition]
                expected.update(mapping_id=condition+"-v1")
            else:
                record = cohort[condition]
                mapping = record["mapping"]
                expected.update(base.metadata(run_id, record, problem, body) if experiment == base.EXPERIMENT
                                else r1.metadata(run_id, record, problem, condition, body))
            if row.get("experiment") != experiment or any(row[k] != v for k, v in expected.items()):
                raise ValueError(f"Source mismatch in {stem} attempt {i}")
            yield row, compare(row, problem, mapping)


def main():
    records = []
    counts = Counter()
    for row, outcomes in observations():
        record = {k: row.get(k) for k in ("run_id", "attempt", "evaluation_id", "experiment",
                                         "problem", "model", "mapping_id", "raw_answer", "finish_reason")}
        records.append(record | outcomes)
        counts[row.get("experiment", "default"), outcomes[STRICT]["status"], outcomes[FORMAT]["status"]] += 1
    folder = pilot.RESULTS / FORMAT
    folder.mkdir(exist_ok=True)
    with (folder/"observations.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    table = [f"experiment,{STRICT},{FORMAT},count", *[f"{e},{s},{t},{n}" for (e,s,t), n in counts.items()]]
    (folder/"transitions.csv").write_text("\n".join(table)+"\n", encoding="utf-8")
    print(*table, sep="\n")
    print(len(records), "observations")


if __name__ == "__main__":
    main()
