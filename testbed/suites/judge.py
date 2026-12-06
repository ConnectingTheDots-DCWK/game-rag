"""Local models judge a generated suite before a person does.

    python3 -I testbed/suites/judge.py pool <suite.json> <run.json> <evidence.json> [--model M ...] [--think]
    python3 -I testbed/suites/judge.py qa <suite.json> [--model M ...] [--think]
    python3 -I testbed/suites/judge.py settle <suite.json> <rulings.json> ... --by M

Reviewing a suite by hand does not scale: UESP's pool alone is over 200
documents, and every question deserves a reading. So each judge (by default
review.JUDGES, one after the other, through Ollama) does the work first:

- pool: grades every document retrieval ranked above a question's first
  judged one, 0, 1 or 2, from the passage that ranked it and the page's
  paragraphs most like the question;
- qa: answers every question from the page head it was written from, or
  says the page does not answer it; for a multi-hop question, also which
  page answers alone, or that both are needed.

A judge must copy the sentence its grade or answer rests on, and the copy
is checked against the text: a grade or answer without a real quote is
invalid (null) and goes to a person. The outcomes, never the quotes, are
written into testbed/reviews/<corpus>.json, under each record's `judged`;
review.py then shows a person what the judges dispute or flag, and the
audit. Replies, quotes included, stay in .cache/judge/, because they quote
the corpus; a rerun asks only what is new.

What the two judges still dispute, a stronger model can settle in their
place (`settle`), from a JSON list of rulings: on a multi-hop question
{id, verdict keep|reject, answers <page>|both, quotes {page: sentence},
note}, which becomes a decision marked `by` that model; on a pooled
document {id, doc, grade, quote}, which goes under the record's
`settled`. Each quote is checked against the whole page, and a ruling
whose quote is not there is left to a person.
"""

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402  (beside this file; -I leaves it off the path)
import review  # noqa: E402

VERSION = 2  # of the prompts below; a change asks every question again
PASSAGE_WORDS = 1500
# Grade 1 is where a person and the judges disagreed most: "useful context"
# read as anything on the same topic to one judge and as nothing to the
# other. So every grade is tied to one test, whether someone answering
# would quote the page, and a 1 has to name the part of the answer it
# supplies.
POOL = ("You judge a search engine over a fantasy world's lore wiki. You get a question "
        "and an excerpt of one wiki page. Grade the page by one test: would someone "
        "writing the answer quote this excerpt?\n"
        "2 = yes, and it is enough: one sentence states the whole answer, explicitly. A "
        "hedged, implied or partial statement is not a 2.\n"
        "1 = yes, but not alone: a sentence states a fact the answer needs and does not "
        "give all of it, such as one part of a two-part answer, the date, place or name "
        "that completes a fact found elsewhere, or the answer only hedged or implied. "
        "Say in `supplies`, in a few words, which part of the answer it gives; if you "
        "cannot name one, the grade is 0.\n"
        "0 = no: it is about the same people, places or topic, but no sentence in it "
        "would change or support the answer.\n"
        "First copy into `quote` the one sentence your grade rests on, word for word; "
        "leave `quote` and `supplies` empty for 0. Judge only by the excerpt, never by "
        "what you know of the world.")
QA = ("You check test questions written about a fantasy world's lore. You get a question "
      "and the page it was written from. Answer it using only the page. Copy into `quote` "
      "the sentence of the page that states the answer, word for word. Set `answerable` "
      "to false if the page does not state the answer: if it only hints at it, if the "
      "passage is related context (a character's monologue, a story) that never states "
      "the fact asked, or if the question rests on something the page does not say.")
QA_HOP = (" This question was written from two pages, FIRST and SECOND. Set `pages` to "
          "FIRST or SECOND if that page alone states the whole answer, and quote it; to "
          "BOTH only if answering takes a fact from each page.")


def norm(text):
    """Text as a quote is compared: no markup, one kind of quote mark and
    of space, lower case."""
    text = re.sub(r"[*_#>`]", "", text)
    text = text.translate(str.maketrans("‘’“”", "''\"\""))
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_quote(quote, text):
    """Whether `quote` is in `text`: whole, or each part around an ellipsis,
    and long enough to mean something."""
    parts = [norm(p) for p in re.split(r"\.\.\.|…", quote or "")]
    parts = [p for p in parts if p]
    body = norm(text)
    return bool(parts) and sum(map(len, parts)) >= 12 and all(p in body for p in parts)


def pool_passage(chunk, page, question, words=PASSAGE_WORDS):
    """What a pool judge reads: the chunk that ranked the page, then the
    page's three paragraphs most like the question that the chunk lacks."""
    want = review.words(question)
    seen = norm(chunk or "")
    paragraphs = [p for p in page.split("\n\n") if p.strip() and norm(p) not in seen]
    best = sorted(range(len(paragraphs)),
                  key=lambda i: (-len(review.words(paragraphs[i]) & want), i))[:3]
    text = "\n\n".join([chunk or ""] + [paragraphs[i] for i in sorted(best)]).strip()
    return " ".join(text.split(" ")[:words])


def pool_outcome(reply, passage):
    """A pool reply as a grade: null if the reply is broken, a grade above
    0 rests on a quote that is not in the passage, or a 1 does not say what
    it supplies."""
    if not isinstance(reply, dict) or reply.get("grade") not in (0, 1, 2):
        return None
    if reply["grade"] > 0 and not verify_quote(reply.get("quote"), passage):
        return None
    if reply["grade"] == 1 and not str(reply.get("supplies") or "").strip():
        return None
    return reply["grade"]


def qa_outcome(reply, page, hop=None):
    """A QA reply as an outcome: answerable null if it claims an answer it
    cannot quote. For a multi-hop question, `hop` is its two pages, (key,
    text) in order, and `answers` says which page answers alone, or "both";
    null if the reply names one page and its quote is not in it."""
    if not isinstance(reply, dict) or not isinstance(reply.get("answerable"), bool):
        out = {"answerable": None}
    elif reply["answerable"] and not verify_quote(reply.get("quote"), page):
        out = {"answerable": None}
    else:
        out = {"answerable": reply["answerable"]}
    if hop:
        which = reply.get("pages") if isinstance(reply, dict) else None
        if which == "BOTH":
            out["answers"] = "both"
        elif which in ("FIRST", "SECOND"):
            key, text = hop[which == "SECOND"]
            out["answers"] = key if verify_quote(reply.get("quote"), text) else None
        else:
            out["answers"] = None
    return out


def suite_and_pages(suite_path):
    """The English suite (decisions belong to its text) and the corpus's
    pages, with their text."""
    suite_path = Path(suite_path).resolve()
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    corpus = review.corpus_of(suite)
    en = suite_path.parent / f"{corpus}.en.json"
    suite = json.loads(en.read_text(encoding="utf-8")) if en.exists() else suite
    docs = generate.manifest((en.parent / suite["corpus"]).resolve())
    return corpus, suite, {d.get("key") or d["id"]: d for d in docs}


def judge(corpus, model, items, think):
    """Asks `model` every item, (qid, text, doc or None, messages, schema,
    outcome), through the cache; writes outcomes into the decisions and
    the replies beside the cache. Returns the outcomes."""
    cache = generate.Cache(f"{corpus}.{model.replace(':', '_')}", review.JUDGE_CACHE)
    replies = generate.Cache(f"{corpus}.replies", review.JUDGE_CACHE)
    outcomes, started, asked = [], time.time(), 0
    for n, (qid, text, doc, messages, schema, outcome) in enumerate(items):
        key = (f"v{VERSION}:{review.sha(json.dumps(messages))}{':think' if think else ''}")
        if key not in cache.data:
            asked += 1
        reply = cache.get(key, lambda: generate.ask(messages, schema, model, temperature=0,
                                                    num_predict=600, think=think))
        replies.data.setdefault(qid, {}).setdefault(model, {})[doc or "qa"] = reply
        outcomes.append((qid, text, doc, outcome(reply)))
        rate = (time.time() - started) / max(1, asked)
        print(f"\r{model}: {n + 1}/{len(items)}, {rate:.1f} s a new question", end="",
              file=sys.stderr)
    print(file=sys.stderr)
    replies.path.write_text(json.dumps(replies.data, indent=1, ensure_ascii=False))
    decisions = review.load(corpus)
    for qid, text, doc, result in outcomes:
        merged = {"grades": {doc: result}} if doc else result
        if not review.merge_judged(decisions, qid, text, model, merged):
            print(f"{qid}: its decision is on other text; not judged", file=sys.stderr)
    review.save(corpus, decisions)
    return outcomes


def pool_items(suite, pages, run, evidence, decisions):
    sample_ids = {q["id"] for q in review.sample(suite["queries"], 100)}
    shots = review.examples(decisions, sample_ids, "pool")
    by_id = {q["id"]: q for q in suite["queries"]}
    # Two a grade, from two questions: enough to show where 1 ends, few
    # enough to leave the excerpt room.
    per_grade = {}
    for qid, doc, grade in shots:
        picked = per_grade.setdefault(grade, [])
        if len(picked) < 2 and qid in by_id and all(qid != t[0] for t in picked):
            picked.append((qid, doc, grade))
    lines = []
    for qid, doc, grade in sorted((t for ts in per_grade.values() for t in ts),
                                  key=lambda t: -t[2]):
        chunk = next((p["text"] for p in evidence.get(qid, []) if p["doc"] == doc), "")
        excerpt = " ".join(pool_passage(chunk, pages[doc]["text"], by_id[qid]["text"])
                           .split(" ")[:250])
        lines.append(f"Question: {by_id[qid]['text']}\nExcerpt: {excerpt}\nA person "
                     f"graded it {grade}.")
    system = POOL + ("\n\nGrades a person gave, to calibrate yours:\n\n" + "\n\n".join(lines)
                     if lines else "")
    schema = {"type": "object", "properties": {"quote": {"type": "string"},
                                               "supplies": {"type": "string"},
                                               "grade": {"type": "integer", "enum": [0, 1, 2]}},
              "required": ["quote", "supplies", "grade"]}
    items = []
    for q in suite["queries"]:
        if not review.is_base(q) or not any(g > 0 for g in q["relevant"].values()):
            continue
        if decisions.get(q["id"], {}).get("verdict") == "reject":
            continue
        _, docs = review.candidates(q, run.get(q["id"], []))
        for doc in docs:
            chunk = next((p["text"] for p in evidence.get(q["id"], []) if p["doc"] == doc), "")
            passage = pool_passage(chunk, pages[doc]["text"], q["text"])
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": f"Question: {q['text']}\n\nExcerpt:\n{passage}"}]
            items.append((q["id"], q["text"], doc, messages, schema,
                          lambda reply, passage=passage: pool_outcome(reply, passage)))
    return items


def qa_items(suite, pages, decisions, corpus):
    sample_ids = {q["id"] for q in review.sample(suite["queries"], 100)}
    shots = review.examples(decisions, sample_ids, "qa")
    # A rejected question is no longer in the suite: its text as generated
    # is in the generator's cache, under its key.
    generated = generate.Cache(corpus).data
    lines = [f"- {'Rejected' if r['verdict'] == 'reject' else 'Kept'}: "
             f"{generated.get(qid.removeprefix('hop:'), '')}"
             f"{(' (' + r['note'] + ')') if r.get('note') else ''}"
             for qid, r in shots if generated.get(qid.removeprefix("hop:"))][:4]
    # A question a person rejected is gone from the suite but is checked
    # still: whether the judges would have flagged it is what says how far
    # their flags can be trusted.
    present = {q["id"] for q in suite["queries"]}
    gone = [{"id": qid, "text": generated[qid.removeprefix("hop:")],
             "relevant": {k: 2 for k in qid.removeprefix("hop:").split("+")}}
            for qid, r in sorted(decisions.items())
            if r.get("verdict") == "reject" and qid not in present
            and generated.get(qid.removeprefix("hop:")) and review.matches(
                r, generated[qid.removeprefix("hop:")])]
    items = []
    for q in suite["queries"] + gone:
        if not review.is_base(q) or not q["relevant"]:
            continue
        keys = list(q["relevant"])
        hop = None
        if q["id"].startswith("hop:"):
            hop = [(k, generate.head(pages[k]["text"], 600)) for k in keys[:2]]
            first, second = (pages[k] for k in keys[:2])
            page = (f"FIRST: {first['title']}\n{generate.head(first['text'], 600)}\n\n"
                    f"SECOND: {second['title']}\n{generate.head(second['text'], 600)}")
        else:
            page = f"{pages[keys[0]]['title']}\n{generate.head(pages[keys[0]]['text'])}"
        system = QA + (QA_HOP if hop else "")
        if lines:
            system += "\n\nA person's earlier calls:\n" + "\n".join(lines)
        props = {"answer": {"type": "string"}, "quote": {"type": "string"},
                 "answerable": {"type": "boolean"}}
        if hop:
            props["pages"] = {"enum": ["FIRST", "SECOND", "BOTH"]}
        schema = {"type": "object", "properties": props, "required": list(props)}
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": f"Question: {q['text']}\n\nPage:\n{page}"}]
        items.append((q["id"], q["text"], None, messages, schema,
                      lambda reply, page=page, hop=hop: qa_outcome(reply, page, hop)))
    return items


def settled(ruling, question, pages, by):
    """A stronger model's ruling on a disputed multi-hop question, as a
    decision marked `by` it; None if the ruling is malformed or a quote it
    keeps the question on is not on its page."""
    pair = list(question["relevant"])[:2]
    note = ruling.get("note") or ""
    if ruling.get("verdict") == "reject":
        return {"verdict": "reject", "qa": True, "note": note, "by": by}
    answers = ruling.get("answers")
    if ruling.get("verdict") != "keep" or answers not in pair + ["both"]:
        return None
    quotes = ruling.get("quotes") or {}
    if not all(verify_quote(quotes.get(k), pages[k]["text"])
               for k in (pair if answers == "both" else [answers])):
        return None
    return {"verdict": "keep", "qa": True, "answers": answers, "note": note, "by": by}


def settled_grade(ruling, pages):
    """A stronger model's grade for a pooled document the judges dispute;
    None if malformed, or a grade above 0 whose quote is not on the page."""
    grade, doc = ruling.get("grade"), ruling.get("doc")
    if grade not in (0, 1, 2) or doc not in pages:
        return None
    if grade > 0 and not verify_quote(ruling.get("quote"), pages[doc]["text"]):
        return None
    return grade


def settle(corpus, suite, pages, rulings, by):
    """Writes `rulings` that hold as decisions; returns how many did not.
    A ruling with a `doc` grades a pooled document; one without settles a
    multi-hop question."""
    by_id = {q["id"]: q for q in suite["queries"]}
    decisions, refused = review.load(corpus), 0
    for ruling in rulings:
        q = by_id.get(ruling.get("id"))
        before = decisions.get(ruling.get("id"), {})
        if "doc" in ruling:
            grade = settled_grade(ruling, pages)
            if (grade is None or not q or not review.matches(before, q["text"])
                    or ruling["doc"] not in review.judged_docs(before)):
                refused += 1
                continue
            mine = before.get("settled", {"by": by, "grades": {}})
            before["settled"] = {"by": by, "grades": {**mine["grades"], ruling["doc"]: grade}}
            continue
        record = settled(ruling, q, pages, by) if q and q["id"].startswith("hop:") else None
        if record is None or (before and not review.matches(before, q["text"])):
            refused += 1
            continue
        decisions[q["id"]] = {**before, **record, "sha": before.get("sha", review.sha(q["text"]))}
    review.save(corpus, decisions)
    return refused


def main(argv):
    usage = __doc__.split("\n\n")[1]
    valued = ("--model", "--by")
    models = [argv[i + 1] for i, a in enumerate(argv) if a == "--model"] or list(review.JUDGES)
    think = "--think" in argv
    args = [a for i, a in enumerate(argv) if not a.startswith("--")
            and (i == 0 or argv[i - 1] not in valued)]
    by = next((argv[i + 1] for i, a in enumerate(argv) if a == "--by"), None)
    if args and args[0] == "settle" and len(args) > 2 and by:
        corpus, suite, pages = suite_and_pages(args[1])
        rulings = [r for f in args[2:] for r in json.loads(Path(f).read_text(encoding="utf-8"))]
        refused = settle(corpus, suite, pages, rulings, by)
        print(f"{len(rulings) - refused} rulings by {by} written, {refused} left to a person",
              file=sys.stderr)
        print("\n".join(review.stats(corpus, suite["queries"], review.load(corpus))),
              file=sys.stderr)
        return
    if not args or args[0] not in ("pool", "qa") or len(args) != (4 if args[0] == "pool" else 2):
        sys.exit(usage)
    corpus, suite, pages = suite_and_pages(args[1])
    decisions = review.load(corpus)
    if args[0] == "pool":
        run = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        evidence = json.loads(Path(args[3]).read_text(encoding="utf-8"))
        items = pool_items(suite, pages, run, evidence, decisions)
    else:
        items = qa_items(suite, pages, decisions, corpus)
    for model in models:
        judge(corpus, model, items, think)
    print("\n".join(review.stats(corpus, suite["queries"], review.load(corpus))), file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
