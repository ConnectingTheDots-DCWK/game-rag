"""Builds a large real corpus for the vector-scan spike (README.md): every
article of SCP series 1 to N, converted as the testbed's SCP corpus is
(testbed/corpora/scp/fetch.py), with a bake manifest, in
.cache/vector-scan/scp/. The articles are CC BY-SA 3.0 and stay there:
only this script is committed.

    python3 -I docs/research/vector-scan/scp_series.py [N]    # default 5

The spike needs real embeddings at the pool sizes a large game reaches,
and the testbed's corpora are 2-4k chunks each. Links and object classes
are left out: the spike only scans vectors.
"""

import importlib.util
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / ".cache" / "vector-scan" / "scp"

spec = importlib.util.spec_from_file_location("fetch", ROOT / "testbed/corpora/scp/fetch.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


def main():
    series = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    OUT.joinpath("en-US").mkdir(parents=True, exist_ok=True)
    documents = []
    for s in range(1, series + 1):
        content = fetch.download(f"content_series-{s}.json")
        for key, page in sorted(content.items()):
            text, _ = fetch.convert(page["raw_content"])
            # Stubs and redirects carry no lore to embed.
            if len(text.split()) < 50:
                continue
            name = page["link"]
            (OUT / "en-US" / f"{name}.md").write_text(f"# {key}\n\n{text}\n", encoding="utf-8")
            documents.append({
                "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"game-rag:vector-scan/scp/{name}")),
                "key": name, "title": key, "path": f"en-US/{name}.md", "links": [],
            })
    (OUT / "manifest.en-US.json").write_text(
        json.dumps({"locale": "en-US", "documents": documents}, indent=1) + "\n", encoding="utf-8")
    print(f"{len(documents)} articles in {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
