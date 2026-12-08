"""Writes a copy of a bake manifest in which every document's importance is
lowered by how many documents link to it, so a hub page counts for less:
-2 * log(1 + in-links) / log(1 + the most in-links any page has), from 0
for a page nothing links to down to -2 for the most linked one. The run's
`importance` weight then decides how much that counts.

    python3 -I docs/research/distractors/hubs.py .cache/corpora/uesp/manifest.en-US.json \
        .cache/corpora/uesp/hubs.manifest.en-US.json

A suite whose `corpus` names the copy runs over it; the copy has to sit
beside the original, since its document paths are relative.
"""

import collections
import json
import math
import sys


def main():
    source, out = sys.argv[1], sys.argv[2]
    manifest = json.load(open(source, encoding="utf-8"))
    docs = manifest["documents"]
    links_in = collections.Counter(l for d in docs for l in d.get("links", []))
    most = math.log1p(max(links_in.values()))
    for d in docs:
        d["importance"] = d.get("importance", 0) - 2 * math.log1p(links_in[d["id"]]) / most
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
