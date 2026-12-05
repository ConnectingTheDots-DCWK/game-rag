"""Derives, from one suite, suites whose every answerable question is asked
by someone who may know only part of the corpus: the answer plus filler.

    python3 -I masks.py <suite.json> <out dir>

Writes <name>.<mask>.json into <out dir>, one per mask:

- all      no mask: the whole corpus, as the original suite's answerable
           questions are mostly asked
- r10 ...  the answer plus random documents, 10, 25, 50 and 100 in all
- role     a role's documents: on SRD the spell list of a class that knows
           every answer, on SCP the object classes of the answers, on UESP
           the scholar's or the traveller's pages

Unanswerable questions are left out: they are judged on leaks, not
accuracy. Fixed seed, so the suites are the same on every run.
"""

import json
import os
import random
import sys

RANDOM_SIZES = (10, 25, 50, 100)
SEED = 20261205

suite_path, out = sys.argv[1], sys.argv[2]
suite = json.load(open(suite_path))
corpus = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(suite_path)), suite["corpus"]))
manifest = json.load(open(corpus))
keys = [d.get("key") or d["id"] for d in manifest["documents"]]

root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
if "/srd/" in corpus:
    classes = json.load(open(os.path.join(root, "testbed/corpora/srd/classes.json")))

    def roles(answers):
        return [set(spells) for spells in classes.values() if answers <= set(spells)]

elif "/scp/" in corpus:
    pages = json.load(open(os.path.join(root, "testbed/corpora/scp/pages.json")))
    of = {p["scp"].lower(): p["class"] for p in pages}
    by_class = {}
    for k, c in of.items():
        by_class.setdefault(c, set()).add(k)

    def roles(answers):
        return [set().union(*(by_class[of[a]] for a in answers))]

elif "/uesp/" in corpus:
    # The roles of testbed/suites/generate.py: a scholar and a traveller.
    kinds = json.load(open(os.path.join(os.path.dirname(corpus), "kinds.json")))
    known = {"scholar": {"history", "book", "god", "magic", "race", "other"},
             "traveller": {"place", "person", "faction", "creature", "item", "race", "other"}}
    by_role = {r: {k for k, kind in kinds.items() if kind in allowed} for r, allowed in known.items()}

    def roles(answers):
        return [keys for keys in by_role.values() if answers <= keys]

else:
    sys.exit(f"no roles known for {corpus}")

rng = random.Random(SEED)
answerable = [q for q in suite["queries"] if any(g > 0 for g in q["relevant"].values())]
masks = {"all": [], "role": []}
masks.update({f"r{n}": [] for n in RANDOM_SIZES})
skipped_roles = 0
for q in answerable:
    answers = {k for k, g in q["relevant"].items() if g > 0}
    base = {k: v for k, v in q.items() if k != "accessible"}
    masks["all"].append(base)
    others = [k for k in keys if k not in answers]
    for n in RANDOM_SIZES:
        fill = rng.sample(others, max(0, n - len(answers)))
        masks[f"r{n}"].append({**base, "accessible": sorted(answers | set(fill))})
    options = roles(answers)
    if options:
        masks["role"].append({**base, "accessible": sorted(rng.choice(options))})
    else:
        skipped_roles += 1

os.makedirs(out, exist_ok=True)
for name, queries in masks.items():
    derived = {**suite, "name": f"{suite['name']}.{name}", "corpus": corpus, "queries": queries}
    with open(os.path.join(out, f"{suite['name']}.{name}.json"), "w") as f:
        json.dump(derived, f, indent=1, ensure_ascii=False)
sizes = [len(q["accessible"]) for q in masks["role"]]
print(
    f"{suite['name']}: {len(answerable)} answerable of {len(suite['queries'])}; "
    f"role masks {len(sizes)} (mean {sum(sizes) / max(1, len(sizes)):.0f} documents"
    f"{f', {skipped_roles} with no role holding every answer' if skipped_roles else ''})",
    file=sys.stderr,
)
