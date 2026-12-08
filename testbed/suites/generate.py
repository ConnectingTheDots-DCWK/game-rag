"""Generates the SRD and SCP suites' questions with a small local model, and
writes the suites.

    python3 -I testbed/suites/generate.py srd    # srd.en, srd.it, srd.it-en
    python3 -I testbed/suites/generate.py scp    # scp.en (needs corpora/scp/fetch.py first)
    python3 -I testbed/suites/generate.py uesp   # uesp.en, uesp.it-en (corpora/uesp/fetch.py)

The temporal suite, uesp.time.en, is written by timeline.py, beside the
intervals it is graded on.

Needs Ollama with qwen3:4b, and qwen3.8:27b for UESP: lore questions and
their Italian need more than the 4B model's translations gave SRD. UESP's
single-page questions and their Italian were written by qwen3.6-27b, no
longer installed; the multi-hop ones by qwen3.8:27b. Answers are cached in
.cache/questions/, so a rerun only asks for what is missing, and the same
model, seed and prompt give the same questions.

What is generated, per corpus:

- one question per document, phrased as a need without the document's name
  (a filter drops any question that names it, then asks once more);
- SRD: each question translated into Italian, for the Italian and the
  cross-lingual suites;
- SCP: a question per pair of linked articles that needs both (multi-hop);
- UESP: questions about lore may name people and places, as a player asking
  a character would, and dozens of pages mention each; multi-hop questions
  for a sample of linked pairs; each question in Italian, asked over the
  English text;
- scoped copies, asked by a character who may know only part of the corpus
  (a class's spell list; a clearance level's object classes): some it can
  answer, some it cannot, which are judged on leaks alone (ADR
  a-question-its-asker-cannot-answer-is-judged-on-leaks).

Judgements are the generating document only (grade 2), or both documents of
a multi-hop pair. Another document that also answers is missed: synthetic
suites undercount relevance, so their absolute numbers are a floor, and they
are for comparing configurations rather than quoting.

A person's review (`review.py`, decisions in testbed/reviews/<corpus>.json)
is applied to the base questions before anything is copied or translated,
with the local judges' pool grades (`judge.py`) once the person's audit
says they can be trusted (`review.gate`):
rejected questions are dropped, rewritten ones rewritten and translated
afresh, and documents pooled judging found relevant are added, to the
scoped copies too where their asker may know them. Without a review the
suites are as generated.
"""

import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review  # noqa: E402  (beside this file; -I leaves it off the path)

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "testbed" / "suites"
CACHE = ROOT / ".cache" / "questions"
MODEL = "qwen3:4b"
LORE_MODEL = "qwen3.8:27b"
SEED = 7
WORDS = 900  # of a document shown to the model; enough to find a fact

ASK = {
    "srd": ("You write test questions for a search engine over a fantasy role-playing "
            "game's spells. Read the spell. Write ONE question a player at the table might "
            "ask, describing a situation or a need that this spell solves, in their own "
            "words. Vary how you start it. Never use the spell's name. One sentence, "
            "concrete, no placeholders."),
    "uesp": ("You write test questions for a search engine over a fantasy world's lore. "
             "Read the page. Write ONE question that a player might ask a character in the "
             "world, and that this page answers: about a specific fact in it (who someone "
             "is or did, where something is, what happened and when, why, what a group "
             "believes or what a book claims). You may name people and places. Do not "
             "mention the page, the article or the book you read. One sentence."),
    "scp": ("You write test questions for a search engine over the SCP Foundation's "
            "archive. Read the article. Write ONE question a Foundation researcher might "
            "ask that this article answers, about a specific fact in it (what the object "
            "does, how it is contained, what happened in a test or incident). One "
            "sentence."),
}
DESCRIBE = ("Reply with a noun phrase of at most eight words naming what the described "
            "object physically is. Do not use any number or code.")
HOP = ("You write test questions for a search engine over the SCP Foundation's archive. "
       "Read both articles. Write ONE question that can only be answered by combining a "
       "fact from the FIRST article with a fact from the SECOND. Never mention SCP "
       "numbers or designations. One sentence.")
TRANSLATE = ("You translate English into natural Italian, as an Italian player would say "
             "it at the table, with the Italian edition's game terms. Put the Italian in "
             "`question`.")


def ask(messages, schema, model, temperature=0.2, num_predict=200, think=False):
    """One reply from a local model through Ollama, held to `schema`; None if
    it was cut off before the JSON closed."""
    body = {"model": model, "stream": False, "think": think, "format": schema,
            "options": {"temperature": temperature, "seed": SEED, "num_ctx": 8192,
                        "num_predict": num_predict},
            "messages": messages}
    req = urllib.request.Request("http://localhost:11434/api/chat",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    reply = json.load(urllib.request.urlopen(req, timeout=300))["message"]["content"]
    try:
        return json.loads(reply)
    except json.JSONDecodeError:
        return None


def chat(system, user, temperature=0.2, field="question", model=MODEL):
    schema = {"type": "object", "properties": {field: {"type": "string"}}, "required": [field]}
    reply = ask([{"role": "system", "content": system}, {"role": "user", "content": user}],
                schema, model, temperature)
    try:
        return reply[field].strip()
    except (TypeError, KeyError):
        return ""  # cut off at num_predict: the callers' checks refuse it


class Cache:
    def __init__(self, name, folder=CACHE):
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{name}.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, key, make):
        if key not in self.data:
            self.data[key] = make()
            self.path.write_text(json.dumps(self.data, indent=1, ensure_ascii=False))
        return self.data[key]


def head(text, words=WORDS):
    return " ".join(text.split()[:words])


def names(title):
    """Words of a document's name that a question must not contain."""
    stop = {"the", "and", "with", "from", "into", "spell", "scp"}
    return {w for w in re.findall(r"[a-z]+", title.lower()) if len(w) > 3 and w not in stop}


def clean(q, title, may_name=False):
    """None if the question names its document (every word of its name, or
    a number) where that is not allowed, is a template left unfilled, is
    about "this article" rather than the world, or is too short to mean
    much."""
    words = set(re.findall(r"[a-z]+", q.lower()))
    name = names(title)
    if (name and name <= words and not may_name) or re.search(r"\bscp-?\s?\d", q, re.I) \
            or "..." in q or "…" in q or len(q.split()) < 6 \
            or re.search(r"\b(this|the) (article|document|page|book|text)\b|\bdoes this\b",
                         q, re.I):
        return None
    return q


def describe(cache, doc):
    """What an SCP object is, in a few words, from its article with its
    designation hidden; "" if the model's answer still carries a number."""
    def make():
        shown = re.sub(re.escape(doc["title"]) + r"(-\w+)?", "the object", head(doc["text"], 250))
        what = chat(DESCRIBE, f"{shown}\n\nWhat is the object, in at most eight words?",
                    field="noun_phrase").strip().rstrip(".")
        return "" if re.search(r"\d|scp", what, re.I) or not what else what
    return cache.get(f"what:{doc['key']}", make)


def unname(q, title, what):
    """An SCP question with its own designation replaced by a description: a
    small model told not to name the object names it anyway, so the name is
    swapped for words afterwards."""
    number = re.escape(title)
    if not re.search(number, q):
        return q
    if not what:
        return ""
    what = what[0].lower() + what[1:]
    if not what.startswith(("the ", "a ", "an ")):
        what = "the " + what
    q = re.sub(number + r"-\w+", f"an instance of {what}", q)
    return re.sub(number, what, q)


ENGLISH = re.compile(r"\b(the|and|you|your|what|how|with|need|can)\b", re.I)


LORE_TRANSLATE = ("You translate English into natural Italian, as an Italian player would "
                  "ask it. Keep the names of people, places and gods as they are. Put the "
                  "Italian in `question`.")


def italian(cache, base, text, system=TRANSLATE, model=MODEL):
    """The Italian of a question; asked again, warmer, if it comes back in
    English, and None if it does twice."""
    def make():
        for attempt in range(2):
            it = chat(system, f"English: {text}", temperature=0.2 + 0.5 * attempt, model=model)
            if len(ENGLISH.findall(it)) < 2:
                return it
        return None
    return cache.get(base, make)


def question(cache, corpus, key, title, text):
    def make():
        for attempt in range(2):
            q = chat(ASK[corpus], f"{title}\n\n{head(text)}", temperature=0.5 + 0.3 * attempt,
                     model=LORE_MODEL if corpus == "uesp" else MODEL)
            if corpus == "scp":
                q = unname(q, title, describe(cache, {"key": key, "title": title, "text": text}))
            if clean(q, title, may_name=corpus == "uesp"):
                return q
        return None
    return cache.get(key, make)


def pick(key, salt, share):
    """A stable pseudo-random choice: the same documents every run."""
    h = int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < share


def manifest(path):
    m = json.loads(path.read_text(encoding="utf-8"))
    for d in m["documents"]:
        d["text"] = (path.parent / d["path"]).read_text(encoding="utf-8")
    return m["documents"]


def write(name, corpus, queries):
    suite = {"name": name, "corpus": corpus, "cutoffs": [1, 5, 10], "queries": queries}
    out = HERE / f"{name}.json"
    out.write_text(json.dumps(suite, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    answerable = sum(1 for q in queries if q["relevant"])
    print(f"wrote {out}: {len(queries)} queries, {answerable} answerable", file=sys.stderr)


def reviewed(corpus, queries):
    """`queries` with the corpus's review applied, and the ids rewritten."""
    decisions = review.load(corpus)
    if not decisions:
        return queries, set()
    is_open, why = review.gate(decisions)
    out, edited, applied, stale = review.apply(queries, decisions, judges=is_open)
    print(f"{corpus}: {applied} review decisions applied"
          f"{f', {len(stale)} stale: ' + ', '.join(stale) if stale else ''}; judges' pool "
          f"grades {'applied' if is_open else 'not applied'} ({why})", file=sys.stderr)
    return out, edited


def translation_key(q, edited):
    """What a question's Italian is cached under: its base question, and for
    a rewritten one the rewrite too, so the Italian follows the text."""
    b = review.base_id(q["id"])
    return f"{b}#{review.sha(q['text'])}" if b in edited else b


def scoped(base, groups, keys_of, salt, share):
    """Scoped copies of `base` queries: for a sample of them, one asker who
    may know the answer and one who may not. An asker is judged only on
    what they may know; one who may know any relevant document can answer,
    so no copy is made for them as one who cannot."""
    out = []
    for q in base:
        doc = next(iter(q["relevant"]))
        if not pick(doc, salt, share):
            continue
        knows = [g for g in sorted(groups) if doc in groups[g]]
        blind = [g for g in sorted(groups) if doc not in groups[g]]
        if knows:
            g = knows[int(hashlib.sha256(doc.encode()).hexdigest(), 16) % len(knows)]
            relevant = {k: v for k, v in q["relevant"].items() if k in groups[g]}
            out.append({**q, "id": f"{g}:{q['id']}", "relevant": relevant,
                        "accessible": keys_of(g)})
        if blind:
            g = blind[int(hashlib.sha256(doc.encode()).hexdigest(), 16) % len(blind)]
            if not any(k in groups[g] for k in q["relevant"]):
                out.append({**q, "id": f"{g}-cannot:{q['id']}", "relevant": {},
                            "accessible": keys_of(g)})
    return out


def srd():
    corpus = ROOT / "testbed" / "corpora" / "srd"
    en = manifest(corpus / "manifest.en-US.json")
    cache, cache_it = Cache("srd"), Cache("srd.it")
    queries = []
    for n, d in enumerate(en):
        q = question(cache, "srd", d["key"], d["title"], d["text"])
        print(f"\r{n + 1}/{len(en)}", end="", file=sys.stderr)
        if q:
            queries.append({"id": d["key"], "text": q, "relevant": {d["key"]: 2}})
    print(file=sys.stderr)
    queries, edited = reviewed("srd", queries)
    classes = json.loads((corpus / "classes.json").read_text())
    groups = {c: set(k) for c, k in classes.items() if len(k) >= 30}
    scopes = scoped(queries, groups, lambda g: sorted(groups[g]), "srd-scope", 0.15)
    for lang, pack in (("en", "en-US"), ("it", "it-IT"), ("it-en", "en-US")):
        out = []
        for q in queries + scopes:
            if lang != "en":
                text = italian(cache_it, translation_key(q, edited), q["text"])
                if text is None:
                    continue
                q = {**q, "text": text}
            out.append(q)
        write(f"srd.{lang}", f"../corpora/srd/manifest.{pack}.json", out)


def scp():
    corpus = ROOT / ".cache" / "corpora" / "scp"
    if not corpus.exists():
        sys.exit("run testbed/corpora/scp/fetch.py first")
    docs = manifest(corpus / "manifest.en-US.json")
    by_id = {d["id"]: d for d in docs}
    cache = Cache("scp")
    queries = []
    for n, d in enumerate(docs):
        q = question(cache, "scp", d["key"], d["title"], d["text"])
        print(f"\r{n + 1}/{len(docs)}", end="", file=sys.stderr)
        if q:
            queries.append({"id": d["key"], "text": q, "relevant": {d["key"]: 2}})
    print(file=sys.stderr)
    hops = []
    for d in docs:
        for link in d.get("links", []):
            other = by_id[link]
            key = f"{d['key']}+{other['key']}"
            q = cache.get(key, lambda: chat(
                HOP, f"FIRST: {d['title']}\n{head(d['text'], 600)}\n\n"
                     f"SECOND: {other['title']}\n{head(other['text'], 600)}"))
            if q:
                for doc in (d, other):
                    q = unname(q, doc["title"], describe(cache, doc))
            if q and not re.search(r"\bscp-?\s?\d", q, re.I):
                hops.append({"id": f"hop:{key}", "text": q,
                             "relevant": {d["key"]: 2, other["key"]: 2}})
    both, _ = reviewed("scp", queries + hops)
    queries = [q for q in both if not q["id"].startswith("hop:")]
    hops = [q for q in both if q["id"].startswith("hop:")]
    classes = json.loads((corpus / "classes.json").read_text())
    # Clearance levels, as the wiki's fiction has them loosely: who may read
    # about which object classes.
    levels = {"level-1": {"safe"}, "level-2": {"safe", "euclid"}}
    groups = {lvl: {k for k, c in classes.items() if c in allowed}
              for lvl, allowed in levels.items()}
    scopes = scoped(queries, groups, lambda g: sorted(groups[g]), "scp-scope", 0.3)
    write("scp.en", "../../.cache/corpora/scp/manifest.en-US.json", queries + hops + scopes)


LORE_HOP = ("You write test questions for a search engine over a fantasy world's lore. "
            "Read both pages. Find a fact on the FIRST page and a fact on the SECOND that "
            "connect: they share a person, place, group or event, and together answer "
            "something neither answers alone. Copy each fact word for word, one sentence "
            "each, into `first` and `second`. Then write ONE question a player might ask a "
            "character in the world whose answer needs both facts, for example by asking "
            "about something in one fact while naming it only through the other. The "
            "question must rest on nothing the two facts do not state, must not be answered "
            "yes or no, and must not mention the pages. You may name people and places. "
            "One sentence. If the pages share no such facts, leave all three fields empty.")
HOP_FIELDS = ("first", "second", "question")
# Who may know what, by the kind of page: a scholar reads histories, books,
# gods and magic; a traveller knows places, people, factions and creatures.
# Races and everything else are common knowledge, known to both.
LORE_ROLES = {"scholar": {"history", "book", "god", "magic", "race", "other"},
              "traveller": {"place", "person", "faction", "creature", "item", "race", "other"}}


def hop_question(reply, first, second):
    """The question of a multi-hop reply, or None: unless it quotes a fact
    from each page as written, it is the invented link or false premise
    that sank most of the first set, and a yes-or-no question is answered
    by a guess as well as by the pages."""
    if not isinstance(reply, dict):
        return None
    q = reply.get("question", "").strip()
    if not (review.verify_quote(reply.get("first"), first)
            and review.verify_quote(reply.get("second"), second)) \
            or re.match(r"(did|does|do|is|was|were|are|has|have|had|can|could|will)\b", q, re.I):
        return None
    return clean(q, "", may_name=True)


def uesp():
    corpus = ROOT / ".cache" / "corpora" / "uesp"
    if not corpus.exists():
        sys.exit("run testbed/corpora/uesp/fetch.py first")
    docs = manifest(corpus / "manifest.en-US.json")
    by_id = {d["id"]: d for d in docs}
    cache, cache_it, hop_cache = Cache("uesp"), Cache("uesp.it"), Cache("uesp.hop")
    queries = []
    for n, d in enumerate(docs):
        q = question(cache, "uesp", d["key"], d["title"], d["text"])
        print(f"\r{n + 1}/{len(docs)}", end="", file=sys.stderr)
        if q:
            queries.append({"id": d["key"], "text": q, "relevant": {d["key"]: 2}})
    print(file=sys.stderr)
    hops = []
    for d in docs:
        for link in d.get("links", []):
            other = by_id[link]
            key = f"{d['key']}+{other['key']}"
            if not pick(key, "uesp-hop", 0.04):
                continue
            first, second = head(d["text"], 600), head(other["text"], 600)
            reply = hop_cache.get(key, lambda: ask(
                [{"role": "system", "content": LORE_HOP},
                 {"role": "user", "content": f"FIRST: {d['title']}\n{first}\n\n"
                                             f"SECOND: {other['title']}\n{second}"}],
                {"type": "object", "properties": {f: {"type": "string"} for f in HOP_FIELDS},
                 "required": list(HOP_FIELDS)},
                LORE_MODEL, num_predict=400))
            q = hop_question(reply, first, second)
            if q:
                hops.append({"id": f"hop:{key}", "text": q,
                             "relevant": {d["key"]: 2, other["key"]: 2}})
    both, edited = reviewed("uesp", queries + hops)
    queries = [q for q in both if not q["id"].startswith("hop:")]
    hops = [q for q in both if q["id"].startswith("hop:")]
    kinds = json.loads((corpus / "kinds.json").read_text())
    groups = {role: {k for k, kind in kinds.items() if kind in allowed}
              for role, allowed in LORE_ROLES.items()}
    scopes = scoped(queries, groups, lambda g: sorted(groups[g]), "uesp-scope", 0.3)
    base = "../../.cache/corpora/uesp/manifest.en-US.json"
    write("uesp.en", base, queries + hops + scopes)
    italian_queries = []
    for q in queries + hops + scopes:
        # A scoped copy asks its base question's text: translated once.
        text = italian(cache_it, translation_key(q, edited), q["text"],
                       system=LORE_TRANSLATE, model=LORE_MODEL)
        if text is not None:
            italian_queries.append({**q, "text": text})
    write("uesp.it-en", base, italian_queries)


if __name__ == "__main__":
    {"srd": srd, "scp": scp, "uesp": uesp}[sys.argv[1] if len(sys.argv) > 1 else ""]()
