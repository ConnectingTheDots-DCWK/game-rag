"""Builds the UESP lore corpus in .cache/corpora/uesp/: a few hundred pages of
the Unofficial Elder Scrolls Pages' Lore namespace as Markdown, plus a bake
manifest. UESP's text is CC BY-SA 2.5. That is a share-alike licence, so
the pages are never committed: only this script and pages.json, the list of
pages and the revisions they were taken at, are.

    python3 -I testbed/corpora/uesp/fetch.py            # build from pages.json
    python3 -I testbed/corpora/uesp/fetch.py --select   # choose pages again
    python3 -I testbed/corpora/uesp/fetch.py --aliases  # ask for their redirects again

The Lore namespace documents the world's background, not game mechanics:
places, people, factions, history, gods, and the books written inside the
world. It is the kind of text game-rag is for, where SRD's spells are a
catalogue a game would rather query exactly.

Source: the wiki's MediaWiki API, `action=parse`, one page a request, a
second apart, under a generic client name. pages.json pins each page's
revision, and a build fetches exactly that revision, so the text is the one
the suites were made against. Rendered HTML rather than plain-text
extracts, because a book's text sits in a template that extracts drop.

Selection (--select). The pages the Lore:Skyrim article links to, and
Lore:Skyrim itself: one province, so the pages link to each other the way a
game's lore does. Kept: not a redirect or disambiguation, not the wiki's
navigation, 150-8,000 words.
Aliases (--aliases). The Lore pages that redirect to each page, as the
other names it goes by (game-rag ADR
*labels-are-the-hosts-and-aliases-are-baked*): a name a reader typed, or a
section's name, which the wiki keeps so that it finds the page. They are
titles, as the pages' own are, so pages.json pins them too.

Each page's kind (place, person, faction, history, god, book, ...) comes
from its Lore categories, and decides which roles may know it. A link is
kept when it points from one selected page to another.
"""

import json
import re
import sys
import time
import urllib.parse
import urllib.request
import uuid
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / ".cache" / "corpora" / "uesp"
RAW = ROOT / ".cache" / "uesp-raw"
API = "https://en.uesp.net/w/api.php"
AGENT = "game-rag-testbed/0.1 (research corpus fetcher)"
HUB = "Lore:Skyrim"
WORDS = (150, 8000)
# The wiki's navigation, not lore: Lore:Main Page is a list of sections,
# linked from every page's header, so it was in nearly every page's links
# and a distractor for questions it cannot answer
# (docs/research/distractors).
NAVIGATION = {"Lore:Main Page"}
# A page's kind, from the first of its categories that names one.
KINDS = (("Lore-Books", "book"), ("Lore-Gods", "god"), ("Lore-Daedra", "god"),
         ("Lore-People", "person"), ("Lore-Factions", "faction"), ("Lore-Places", "place"),
         ("Lore-History", "history"), ("Lore-Events", "history"), ("Lore-Races", "race"),
         ("Lore-Creatures", "creature"), ("Lore-Flora", "creature"), ("Lore-Magic", "magic"),
         ("Lore-Items", "item"))
# Chrome, not lore: infoboxes and other tables, images and galleries, the
# table of contents, edit links, footnote markers and the footnotes.
SKIP = {"thumb", "gallery", "toc", "mw-editsection", "reference", "references",
        "mw-references-wrap", "mw-cite-backlink", "noprint", "hatnote", "dablink"}
BLOCK = {"p", "div", "blockquote", "li", "dd", "dt", "h2", "h3", "h4", "h5", "h6", "hr"}


def api(**params):
    query = {"format": "json", "formatversion": "2", **params}
    req = urllib.request.Request(f"{API}?{urllib.parse.urlencode(query)}",
                                 headers={"User-Agent": AGENT})
    time.sleep(1)
    return json.load(urllib.request.urlopen(req, timeout=60))


def parse(title=None, revision=None):
    """A page's rendered HTML, links, categories and revision; cached in
    .cache/uesp-raw/ by revision, so a rebuild asks the wiki nothing."""
    if revision is not None:
        cached = RAW / f"{revision}.json"
        if cached.exists():
            return json.loads(cached.read_text(encoding="utf-8"))
    which = {"oldid": revision} if revision is not None else {"page": title, "redirects": "1"}
    print(f"fetching {title or revision}", file=sys.stderr)
    p = api(action="parse", prop="text|links|categories|revid|displaytitle", **which)["parse"]
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"{p['revid']}.json").write_text(json.dumps(p), encoding="utf-8")
    return p


def redirects(titles):
    """The Lore pages that redirect to each of `titles`, without the
    namespace: fifty titles a request, as the API allows."""
    found = {t: [] for t in titles}
    titles = sorted(titles)
    for i in range(0, len(titles), 50):
        params = {"action": "query", "prop": "redirects", "rdlimit": "max",
                  "titles": "|".join(titles[i:i + 50])}
        while True:
            print(f"redirects {i}/{len(titles)}", file=sys.stderr)
            r = api(**params)
            for page in r["query"]["pages"]:
                for rd in page.get("redirects", []):
                    if rd["title"].startswith("Lore:"):
                        found[page["title"]].append(rd["title"].removeprefix("Lore:"))
            if "continue" not in r:
                break
            params.update(r["continue"])
    return {t: sorted(set(a)) for t, a in found.items()}


class Markdown(HTMLParser):
    """Rendered wiki HTML to Markdown: paragraphs, headings, bold, italics,
    list items and quotes; links kept as their text."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if self.skip:
            if tag == self.skip[-1][0] or tag in ("div", "table", "span", "sup", "ol", "ul"):
                self.skip.append((tag,))
            return
        classes = set((a.get("class") or "").split())
        if tag in ("table", "script", "style", "sup") or classes & SKIP:
            self.skip.append((tag,))
            return
        if tag in BLOCK:
            self.out.append("\n\n")
        if tag in ("h2", "h3", "h4", "h5", "h6"):
            self.out.append("#" * int(tag[1]) + " ")
        elif tag == "li":
            self.out.append("- ")
        elif tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("em", "i"):
            self.out.append("*")
        elif tag == "br":
            self.out.append("\n")

    def handle_endtag(self, tag):
        if self.skip:
            if tag == self.skip[-1][0]:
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
        t = re.sub(r"\*\*\s*\*\*|(?<!\*)\*\s*\*(?!\*)", "", t)
        t = "\n".join(l.strip() for l in t.split("\n"))
        # The footnotes' section keeps only a note that they are unofficial.
        t = re.sub(r"(?ms)^#{2,6} (References|Notes)\n.*?(?=^#{2,6} |\Z)", "", t)
        # A heading whose section held only tables or images says nothing.
        t = re.sub(r"(?m)^(#{2,6} .*)\n+(?=#{2,6} |\Z)", "", t)
        return re.sub(r"\n{3,}", "\n\n", t).strip()


def markdown(title, html):
    m = Markdown()
    m.feed(html)
    return f"# {title.removeprefix('Lore:')}\n\n{m.text()}\n"


def kind(categories):
    names = [c["category"] if isinstance(c, dict) else c for c in categories]
    names = [n.replace("_", " ") for n in names]
    for prefix, k in KINDS:
        if any(n.startswith(prefix.replace("_", " ")) for n in names):
            return k
    return "other"


def slug(title):
    return re.sub(r"[^a-z0-9]+", "-", title.removeprefix("Lore:").lower()).strip("-")


def lore_links(p):
    return {l["title"] for l in p.get("links", []) if l.get("ns") == 130 and l.get("exists")}


def select():
    hub = parse(HUB)
    candidates = sorted(lore_links(hub) | {HUB})
    chosen = {}
    for t in candidates:
        p = hub if t == HUB else parse(t)
        if p["title"] != t or p["title"] in chosen or t in NAVIGATION:  # a redirect, or one already taken
            continue
        cats = [c["category"] for c in p.get("categories", [])]
        if any("Disambiguation" in c for c in cats):
            continue
        words = len(markdown(t, p["text"]).split())
        if WORDS[0] <= words <= WORDS[1]:
            chosen[t] = p
    return chosen


def main():
    pages_file = HERE / "pages.json"
    if "--select" in sys.argv:
        pinned, fetched = {}, select()
    else:
        pinned = {p["title"]: p for p in json.loads(pages_file.read_text(encoding="utf-8"))}
        fetched = {t: parse(t, p["revision"]) for t, p in pinned.items()}
    titles = sorted(fetched)
    if "--aliases" in sys.argv or "--select" in sys.argv:
        aliases = redirects(titles)
    else:
        aliases = {t: pinned[t].get("aliases", []) for t in titles}
    OUT.joinpath("en-US").mkdir(parents=True, exist_ok=True)
    for old in OUT.joinpath("en-US").glob("*.md"):
        old.unlink()
    doc_id = lambda t: str(uuid.uuid5(uuid.NAMESPACE_URL, f"game-rag:testbed/uesp/{slug(t)}"))
    among = set(titles)
    pages, documents, kinds = [], [], {}
    for t in titles:
        p = fetched[t]
        key = slug(t)
        k = pinned[t]["kind"] if t in pinned else kind(p.get("categories", []))
        (OUT / "en-US" / f"{key}.md").write_text(markdown(t, p["text"]), encoding="utf-8")
        pages.append({"title": t, "revision": p["revid"], "kind": k,
                      "url": "https://en.uesp.net/wiki/" + urllib.parse.quote(t.replace(" ", "_")),
                      "aliases": aliases[t]})
        links = sorted((lore_links(p) & among) - {t})
        documents.append({"id": doc_id(t), "key": key, "title": t.removeprefix("Lore:"),
                          "path": f"en-US/{key}.md", "links": [doc_id(l) for l in links],
                          "aliases": aliases[t]})
        kinds[key] = k
    (OUT / "manifest.en-US.json").write_text(
        json.dumps({"locale": "en-US", "documents": documents}, indent=2) + "\n", encoding="utf-8")
    (OUT / "kinds.json").write_text(json.dumps(kinds, indent=2) + "\n", encoding="utf-8")
    if "--select" in sys.argv or "--aliases" in sys.argv:
        pages_file.write_text(json.dumps(pages, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    counts = {}
    for k in kinds.values():
        counts[k] = counts.get(k, 0) + 1
    links = sum(len(d["links"]) for d in documents)
    print(f"{len(documents)} pages in {OUT}; {links} links between them; kinds {counts}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
