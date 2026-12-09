"""Look-alike masks: does a character who knows pages that resemble the
answer find it less often than one who knows as many random pages?

    python3 -I docs/research/corpus-shape/masks.py neighbours <suite.json> <out dir>
    python3 -I docs/research/corpus-shape/masks.py masks <suite.json> <neighbours run.json> <out dir>

`neighbours` writes <name>.neighbours.json: one query per page of the
suite's corpus, the page's title and its first 100 words, whose answer is
the page itself. Run it dense-only with no links
(`--weights lexical=0,link=0,backlink=0`) and the pages it returns after
the page itself are the pages that read most like it.

`masks` writes, for every answerable question, the answer plus that many
pages in all: `near<n>`, the pages most like the answer (taken in turn
from each answer's neighbours), and `rand<n>`, random ones, n = 10, 25, 50.
Unanswerable questions are left out. Fixed seed.
"""

import json
import os
import random
import re
import sys

SIZES = (10, 25, 50)
SEED = 20261209
LEAD = 100


def corpus_of(suite_path, suite):
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(suite_path)), suite["corpus"]))


def lead(markdown, words=LEAD):
    text = re.sub(r"^#+\s.*$", "", markdown, flags=re.M)
    text = re.sub(r"[*_>|`]", " ", text)
    return " ".join(text.split()[:words])


def neighbours(suite_path, out):
    suite = json.load(open(suite_path, encoding="utf-8"))
    corpus = corpus_of(suite_path, suite)
    manifest = json.load(open(corpus, encoding="utf-8"))
    queries = []
    for d in manifest["documents"]:
        key = d.get("key") or d["id"]
        md = open(os.path.join(os.path.dirname(corpus), d["path"]), encoding="utf-8").read()
        queries.append({"id": key, "text": f"{d['title']}. {lead(md)}", "relevant": {key: 2}})
    derived = {"name": f"{suite['name']}.neighbours", "corpus": corpus, "cutoffs": [1, 60],
               "queries": queries}
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{suite['name']}.neighbours.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(derived, f, indent=1, ensure_ascii=False)
    print(path, file=sys.stderr)


def masks(suite_path, run_path, out):
    suite = json.load(open(suite_path, encoding="utf-8"))
    corpus = corpus_of(suite_path, suite)
    keys = [d.get("key") or d["id"] for d in json.load(open(corpus, encoding="utf-8"))["documents"]]
    near = json.load(open(run_path, encoding="utf-8"))
    rng = random.Random(SEED)
    made = {f"{kind}{n}": [] for n in SIZES for kind in ("near", "rand")}
    for q in suite["queries"]:
        answers = sorted(k for k, g in q["relevant"].items() if g > 0)
        if not answers:
            continue
        base = {k: v for k, v in q.items() if k != "accessible"}
        lists = [[k for k in near[a] if k not in answers] for a in answers]
        alike = []
        for i in range(max(map(len, lists))):
            for l in lists:
                if i < len(l) and l[i] not in alike:
                    alike.append(l[i])
        others = [k for k in keys if k not in answers]
        for n in SIZES:
            fill = n - len(answers)
            made[f"near{n}"].append({**base, "accessible": sorted(set(answers) | set(alike[:fill]))})
            made[f"rand{n}"].append({**base, "accessible": sorted(set(answers) | set(rng.sample(others, fill)))})
    os.makedirs(out, exist_ok=True)
    for name, queries in made.items():
        derived = {**suite, "name": f"{suite['name']}.{name}", "corpus": corpus, "queries": queries}
        with open(os.path.join(out, f"{suite['name']}.{name}.json"), "w", encoding="utf-8") as f:
            json.dump(derived, f, indent=1, ensure_ascii=False)
    print(f"{suite['name']}: {len(made['near10'])} answerable questions", file=sys.stderr)


if __name__ == "__main__":
    {"neighbours": lambda: neighbours(*sys.argv[2:4]),
     "masks": lambda: masks(*sys.argv[2:5])}[sys.argv[1]]()
