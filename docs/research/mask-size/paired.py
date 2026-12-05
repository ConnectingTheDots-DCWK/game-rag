"""Paired bootstrap of the MRR difference between two runs of one suite.

    python3 -I paired.py <suite.json> <a.run.json> <b.run.json>

Prints MRR of a, MRR of b, b − a and its 95% interval over the answerable
questions (10,000 resamples, fixed seed). Paired: each resample takes the
same questions for both runs, so the interval is narrower than comparing
two reports' own intervals, and says whether b beats a on these questions.
"""

import json
import random
import sys

suite = json.load(open(sys.argv[1]))
a, b = (json.load(open(p)) for p in sys.argv[2:4])


def rr(run, q):
    for i, d in enumerate(run.get(q["id"], [])):
        if q["relevant"].get(d, 0) > 0:
            return 1 / (i + 1)
    return 0.0


qs = [q for q in suite["queries"] if any(g > 0 for g in q["relevant"].values())]
diffs = [rr(b, q) - rr(a, q) for q in qs]
n = len(qs)
ma = sum(rr(a, q) for q in qs) / n
mb = sum(rr(b, q) for q in qs) / n
rng = random.Random(7)
boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
print(f"{ma:.3f} {mb:.3f} {mb - ma:+.3f} [{boots[250]:+.3f}, {boots[9749]:+.3f}] n={n}")
