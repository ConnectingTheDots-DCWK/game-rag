"""A copy of a suite whose corpus has every page cut after its first
`words` words, at the end of a line. The suites' questions were written
from each page's first 900 words (two-page ones from 600), so every answer
survives the cut; what goes is the rest of the long pages.

    python3 -I docs/research/corpus-shape/truncate.py <suite.json> <words> <out dir>

The cut pages and their manifest go beside the corpus's own, in .cache/.
"""

import json
import os
import sys


def cut(markdown, words):
    out, n = [], 0
    for line in markdown.splitlines():
        if n >= words:
            break
        out.append(line)
        n += len(line.split())
    return "\n".join(out) + "\n"


def main():
    suite_path, words, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    suite = json.load(open(suite_path, encoding="utf-8"))
    corpus = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(suite_path)), suite["corpus"]))
    base = os.path.dirname(corpus)
    manifest = json.load(open(corpus, encoding="utf-8"))
    folder = f"cut{words}"
    for d in manifest["documents"]:
        md = open(os.path.join(base, d["path"]), encoding="utf-8").read()
        d["path"] = f"{folder}/{os.path.basename(d['path'])}"
        os.makedirs(os.path.join(base, folder), exist_ok=True)
        with open(os.path.join(base, d["path"]), "w", encoding="utf-8") as f:
            f.write(cut(md, words))
    name = os.path.basename(corpus).replace("manifest.", f"manifest.{folder}.")
    with open(os.path.join(base, name), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    os.makedirs(out, exist_ok=True)
    derived = {**suite, "name": f"{suite['name']}.{folder}", "corpus": os.path.join(base, name)}
    with open(os.path.join(out, f"{suite['name']}.{folder}.json"), "w", encoding="utf-8") as f:
        json.dump(derived, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
