"""Page length against retrieval, from a run over a whole corpus.

    python3 -I docs/research/corpus-shape/length.py <suite.json> <run.json>

Two things, by quartile of page length in words:
- as an answer: MRR and Hit@1 of the single-page questions (an id with
  no `kind:` prefix) whose one relevant page is in that quartile;
- as a distractor: how often a page of that quartile is in a question's
  top 10 without being relevant, per page, over all answerable questions.
"""

import collections
import json
import os
import sys


def main():
    suite_path, run_path = sys.argv[1], sys.argv[2]
    suite = json.load(open(suite_path, encoding="utf-8"))
    corpus = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(suite_path)), suite["corpus"]))
    docs = json.load(open(corpus, encoding="utf-8"))["documents"]
    words = {}
    for d in docs:
        md = open(os.path.join(os.path.dirname(corpus), d["path"]), encoding="utf-8").read()
        words[d.get("key") or d["id"]] = len(md.split())
    ranked = sorted(words, key=words.get)
    quartile = {k: 4 * i // len(ranked) for i, k in enumerate(ranked)}
    bounds = [(words[ranked[len(ranked) * q // 4]], words[ranked[len(ranked) * (q + 1) // 4 - 1]])
              for q in range(4)]
    run = json.load(open(run_path, encoding="utf-8"))
    rr, h1 = collections.defaultdict(list), collections.defaultdict(list)
    crowd = collections.Counter()
    asked = 0
    for q in suite["queries"]:
        relevant = {k for k, g in q["relevant"].items() if g > 0}
        if not relevant:
            continue
        asked += 1
        top = run.get(q["id"], [])
        for k in top[:10]:
            if k not in relevant:
                crowd[quartile[k]] += 1
        if ":" not in q["id"] and len(relevant) == 1:
            (page,) = relevant
            rr[quartile[page]].append(next((1 / p for p, k in enumerate(top, 1) if k in relevant), 0.0))
            h1[quartile[page]].append(float(bool(top) and top[0] in relevant))
    print(f"{asked} answerable questions over {len(words)} pages")
    print("quartile  words        answer: questions  MRR    Hit@1   distractor: top-10 places per page")
    per = collections.Counter(quartile.values())
    for q in range(4):
        n = len(rr[q])
        print(f"  {q + 1}       {bounds[q][0]:>5}-{bounds[q][1]:<6}  {n:>9}  "
              f"{sum(rr[q]) / max(n, 1):.3f}  {sum(h1[q]) / max(n, 1):.3f}   "
              f"{crowd[q] / per[q]:.2f}")


if __name__ == "__main__":
    main()
