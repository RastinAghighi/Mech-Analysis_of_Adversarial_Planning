"""Reproducible Appendix B.1 word draws with no performance-based selection."""
import csv
from functools import cache
from hashlib import sha256
import json
import random
import re
from zipfile import ZipFile

from blocksworld import DATA
from prompts import IDENTITY, TOKEN, inverse

REV = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
SHA = "54ed02917d6771dcc3e8141218960d020947f7f2ccfd9ac9b320979349746015"
URL = f"https://raw.githubusercontent.com/nltk/nltk_data/{REV}/packages/corpora/words.zip"
SEEDS = (3101, 3102, 3103, 3104)
POLICY = "en + en-basic, ASCII identifier, case-sensitive, distinct sorted names excluding canonical labels, sample without replacement"
OUT = DATA / "random_swapper"


@cache
def words():
    path = DATA/"words.zip"
    if sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("NLTK words archive checksum mismatch")
    with ZipFile(path) as archive:
        pool = {line.decode("ascii") for part in ("words/en", "words/en-basic")
                for line in archive.read(part).splitlines()}
    return sorted(w for w in pool - IDENTITY.keys() if re.fullmatch(TOKEN, w))


def generate(seeds=SEEDS):
    for seed in seeds:
        mapping = dict(zip(IDENTITY, random.Random(seed).sample(words(), len(IDENTITY))))
        inverse(mapping)
        yield dict(mapping_id=f"random-v1-{seed}", mode="random", seed=seed, mapping=mapping,
                   source=URL, license="public domain (NLTK index)", sha256=SHA, filter=POLICY,
                   pool_size=len(words()), algorithm="Python 3.12 random.Random.sample")


def load():
    rows = [json.loads(line) for line in (OUT/"mappings.jsonl").read_text().splitlines()]
    if rows != list(generate()):
        raise ValueError("Random-Swapper cohort disagrees with seeded draws")
    return {row["mapping_id"]: row for row in rows}


def main():
    rows = list(generate())
    OUT.mkdir(exist_ok=True)
    (OUT/"mappings.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    table = [["symbol", *[r["mapping_id"] for r in rows]]]
    table.extend([s, *[row["mapping"][s] for row in rows]] for s in IDENTITY)
    with (OUT/"vocabulary.csv").open("w", newline="") as f:
        csv.writer(f).writerows(table)
    lines = ["# Fixed Random-Swapper draws", "", POLICY, "", f"Eligible words: {len(words())}", "",
             "| " + " | ".join(table[0]) + " |", "|"+"---|"*5]
    lines.extend("| " + " | ".join(row)+" |" for row in table[1:])
    (OUT/"vocabulary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
