"""Scores runs of one suite per kind of question (the id's prefix before
`:`, else single): MRR, Hit@10, and the share whose relevant pages are all
in the top 10. Each run after the first is compared with the first, paired
over the same questions, with a bootstrap 95% interval.

    python3 -I docs/research/distractors/report.py testbed/suites/uesp.en.json \
        every=docs/research/distractors/results/uesp.en.every-link.json \
        one=docs/research/distractors/results/uesp.en.one-link.json
"""

import json
import random
import sys


def kind(query_id):
    return query_id.split(":")[0] if ":" in query_id else "single"


def per_query(queries, run):
    out = {}
    for q in queries:
        relevant = {k for k, g in q["relevant"].items() if g > 0}
        top = run.get(q["id"], [])
        rr = next((1 / p for p, k in enumerate(top, 1) if k in relevant), 0.0)
        out[q["id"]] = (rr, float(bool(relevant & set(top[:10]))),
                        float(relevant <= set(top[:10])))
    return out


def paired(before, after, n=10000, seed=7):
    rnd = random.Random(seed)
    d = [b - a for a, b in zip(before, after)]
    means = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    suite = json.load(open(sys.argv[1], encoding="utf-8"))
    queries = [q for q in suite["queries"] if any(g > 0 for g in q["relevant"].values())]
    runs = [(a.split("=", 1)[0], json.load(open(a.split("=", 1)[1], encoding="utf-8")))
            for a in sys.argv[2:]]
    scored = [(name, per_query(queries, run)) for name, run in runs]
    base = scored[0][1]
    for k in ["all"] + sorted({kind(q["id"]) for q in queries}):
        ids = [q["id"] for q in queries if k == "all" or kind(q["id"]) == k]
        print(f"{k}, {len(ids)} questions")
        for name, s in scored:
            v = [s[i] for i in ids]
            line = (f"  {name:10} MRR {sum(x[0] for x in v) / len(v):.3f}"
                    f"  Hit@10 {sum(x[1] for x in v) / len(v):.3f}"
                    f"  all@10 {sum(x[2] for x in v) / len(v):.3f}")
            if s is not base:
                m, lo, hi = paired([base[i][2] for i in ids], [s[i][2] for i in ids])
                line += f"  (all@10 {m:+.3f}, {lo:+.3f} to {hi:+.3f})"
            print(line)


if __name__ == "__main__":
    main()
