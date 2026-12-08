"""Builds the SCP corpus in .cache/corpora/scp/: about 200 articles of the
SCP Foundation wiki as Markdown, plus a bake manifest. The articles are
CC BY-SA 3.0. That is a share-alike licence, so they are never committed:
only this script and pages.json, the list of pages and their authors, are.

    python3 -I testbed/corpora/scp/fetch.py            # build from pages.json
    python3 -I testbed/corpora/scp/fetch.py --select   # choose pages again

The source is scp-data (https://scp-data.tedivm.com), a daily export of
the wiki. It has each page's rendered HTML, tags and links. pages.json
pins each page by the SHA-256 of its HTML. When the wiki has changed a page
since, the script says so and builds anyway: the suite's questions were
made against the pinned text, so a changed page is a reason to look, not
to stop.

Selection (--select). From series 1, the highest-rated articles with one
clear object class (Safe, Euclid or Keter) and 250-2,500 words of text are
taken, 200 of them. The object class is kept, because a clearance level
decides which classes a character may read about. A link is kept when it
points from one selected article to another in the article's text, not in
the wiki's previous/next navigation.
"""

import hashlib
import json
import re
import sys
import urllib.request
import uuid
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / ".cache" / "scp-data"
OUT = ROOT / ".cache" / "corpora" / "scp"
BASE = "https://scp-data.tedivm.com/data/scp/items/"
CLASSES = ("safe", "euclid", "keter")
COUNT = 200
# Blocks that are chrome, not article: the licence box, folded-block
# toggles, the wiki's navigation and rating widgets, the ACS header bar.
SKIP = ("licensebox", "collapsible-block-folded", "collapsible-block-unfolded-link",
        "footer-wikiwalk-nav", "page-rate-widget-box", "anom-bar", "creditRate",
        "credit", "code")
BLOCK = {"p", "div", "blockquote", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table", "hr"}


def download(name):
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / name
    if not path.exists():
        print(f"fetching {BASE}{name}", file=sys.stderr)
        path.write_bytes(urllib.request.urlopen(BASE + name).read())
    return json.loads(path.read_text(encoding="utf-8"))


class Markdown(HTMLParser):
    """Rendered wiki HTML to plain Markdown: paragraphs, headings, bold and
    italics, list items; links kept as their text, and their targets
    collected."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip, self.links = [], [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if self.skip:
            if tag in ("div", "span", "a", "pre", "code"):
                self.skip.append(tag)
            return
        cls = a.get("class") or ""
        if tag == "img":
            return
        if tag in ("script", "style", "pre") or any(c in cls.split() for c in SKIP):
            self.skip.append(tag)
            return
        if tag in BLOCK:
            self.out.append("\n\n")
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.out.append("#" * (int(tag[1]) + 1) + " ")
        elif tag == "li":
            self.out.append("- ")
        elif tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("em", "i"):
            self.out.append("*")
        elif tag == "br":
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append(" | ")
        elif tag == "a":
            m = re.fullmatch(r"/(scp-\d{3,4})", a.get("href") or "")
            if m:
                self.links.append(m[1])

    def handle_endtag(self, tag):
        if self.skip:
            if tag == self.skip[-1]:
                self.skip.pop()
            return
        if tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("em", "i"):
            self.out.append("*")
        elif tag in BLOCK:
            self.out.append("\n\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(re.sub(r"\s+", " ", data))

    def text(self):
        t = "".join(self.out)
        t = re.sub(r"\*\*\s*\*\*|\*\s*\*(?!\*)", "", t)
        t = "\n".join(l.strip() for l in t.split("\n"))
        return re.sub(r"\n{3,}", "\n\n", t).strip()


def convert(html):
    body = html.split('<div id="page-content">', 1)[-1]
    m = Markdown()
    m.feed(body)
    return m.text(), m.links


def author(html, fallback):
    m = re.search(r'</a>" by (.+?), from the', html)
    return m[1] if m else fallback


def object_class(tags):
    found = [c for c in CLASSES if c in tags]
    return found[0] if len(found) == 1 else None


def select(index, content):
    chosen = []
    for key, entry in sorted(index.items(), key=lambda kv: -int(kv[1].get("rating") or 0)):
        if entry.get("series") != "series-1" or key not in content:
            continue
        cls = object_class(entry.get("tags") or [])
        text, _ = convert(content[key]["raw_content"])
        if cls is None or not 250 <= len(text.split()) <= 2500:
            continue
        chosen.append(key)
        if len(chosen) == COUNT:
            break
    return sorted(chosen, key=lambda k: index[k]["scp_number"])


def main():
    index = download("index.json")
    content = download("content_series-1.json")
    pages_file = HERE / "pages.json"
    if "--select" in sys.argv:
        keys = select(index, content)
        pinned = {}
    else:
        pinned = {p["scp"]: p for p in json.loads(pages_file.read_text(encoding="utf-8"))}
        keys = list(pinned)
    selected = {index[k]["link"]: k for k in keys}
    OUT.joinpath("en-US").mkdir(parents=True, exist_ok=True)
    for old in OUT.joinpath("en-US").glob("*.md"):
        old.unlink()
    pages, documents, drift = [], [], []
    for k in keys:
        entry, html = index[k], content[k]["raw_content"]
        digest = hashlib.sha256(html.encode()).hexdigest()
        if k in pinned and pinned[k]["sha256"] != digest:
            drift.append(k)
        text, links = convert(html)
        n = entry["scp_number"]
        # The wiki's previous/next navigation links every article to its
        # neighbours; only a mention in the text is a real link.
        links = sorted({l for l in links if l in selected and l != entry["link"]})
        key = entry["link"]
        cls = object_class(entry.get("tags") or [])
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"game-rag:testbed/scp/{key}"))
        (OUT / "en-US" / f"{key}.md").write_text(f"# {k}\n\n{text}\n", encoding="utf-8")
        pages.append({
            "scp": k, "url": entry["url"], "author": author(html, entry.get("creator")),
            "class": cls, "sha256": pinned.get(k, {}).get("sha256", digest),
            "revised": entry["history"][-1]["date"] if entry.get("history") else None,
        })
        documents.append({"id": doc_id, "key": key, "title": k, "path": f"en-US/{key}.md",
                          "links": [str(uuid.uuid5(uuid.NAMESPACE_URL, f"game-rag:testbed/scp/{l}"))
                                    for l in links],
                          "_class": cls, "_number": n})
    for d in documents:
        d.pop("_number")
    classes = {d["key"]: d.pop("_class") for d in documents}
    (OUT / "manifest.en-US.json").write_text(
        json.dumps({"locale": "en-US", "documents": documents}, indent=2) + "\n", encoding="utf-8")
    (OUT / "classes.json").write_text(json.dumps(classes, indent=2) + "\n", encoding="utf-8")
    if "--select" in sys.argv:
        pages_file.write_text(json.dumps(pages, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    linked = sum(1 for d in documents if d["links"])
    print(f"{len(documents)} articles in {OUT}; {linked} link to another; "
          f"changed since pinned: {', '.join(drift) or 'none'}", file=sys.stderr)


if __name__ == "__main__":
    main()
