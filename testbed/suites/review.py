"""A person's review of a generated suite, in the terminal.

    python3 -I testbed/suites/review.py pool <suite.json> <run.json> [<evidence.json>]
    python3 -I testbed/suites/review.py qa <suite.json> [--n 100]
    python3 -I testbed/suites/review.py stats <corpus>

Generated suites have two known faults: each question is judged against
the page it was written from only, though in lore many pages tell the same
fact, and nobody has read the questions. Two jobs fix them:

- pool: pooled judging. For the questions retrieval ranks worst, the
  documents it ranked above the first judged one are shown one at a time,
  each with the passage that ranked it, to grade 0, 1 or 2 (the testbed's
  grades). The run and its evidence come from
  `game-rag-testbed run <suite> --out <run> --evidence <evidence>`; both go
  in .cache/review/, because evidence quotes the corpus.
- qa: a fixed random sample of the questions, each next to its source page,
  kept, rejected or rewritten. The share rejected is the suite's noise
  rate, which `stats` reports with its interval.

Decisions are written to testbed/reviews/<corpus>.json after each one, so
quitting loses nothing and a rerun goes on where the last stopped. They
hold question ids, question text and document keys, never corpus text, and
are committed: generate.py applies them, so a suite rebuilt from its
questions comes out reviewed. A decision belongs to the question it was
made on, by the hash of its English text: one regenerated since is stale,
reported and not applied.
"""

import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVIEWS = ROOT / "testbed" / "reviews"
SEED = 20261205
DEPTH = 5  # documents above the first relevant one shown for grading
STOP = set("what which where when who whom whose does have that this with from they them "
           "their there were been into about would could should after before other than "
           "some most more such only also".split())


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def base_id(qid):
    """A scoped copy (`scholar:key`, `scholar-cannot:key`) asks its base
    question; a multi-hop id (`hop:a+b`) and a plain one are their own."""
    return qid if qid.startswith("hop:") else qid.split(":")[-1]


def is_base(q):
    return q["id"] == base_id(q["id"])


def corpus_of(suite):
    return suite["name"].split(".")[0]


def load(corpus):
    path = REVIEWS / f"{corpus}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save(corpus, decisions):
    """Atomically: a crash mid-write leaves the previous file whole."""
    REVIEWS.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=REVIEWS, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(decisions.items())), f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, REVIEWS / f"{corpus}.json")


def matches(record, text):
    """Whether a decision was made on this question: the text it was made
    on, or the text it rewrote that one to."""
    return record.get("sha") == sha(text) or record.get("text") == text


def apply(queries, decisions):
    """The base questions with their decisions applied, in order: rejected
    ones dropped, rewritten ones rewritten, pooled grades added to their
    judgements. Returns (queries, ids rewritten, applied, stale): a decision
    whose question is gone or was regenerated is stale and changes nothing."""
    out, edited, applied = [], set(), set()
    for q in queries:
        r = decisions.get(q["id"])
        if r is None or not matches(r, q["text"]):
            out.append(q)
            continue
        applied.add(q["id"])
        if r.get("verdict") == "reject":
            continue
        q = dict(q)
        if r.get("verdict") == "edit" and r.get("text"):
            q["text"] = r["text"]
            edited.add(q["id"])
        added = {d: g for d, g in r.get("grades", {}).items() if g > 0 and d not in q["relevant"]}
        if added:
            q["relevant"] = {**q["relevant"], **added}
        out.append(q)
    return out, edited, len(applied), sorted(set(decisions) - applied)


def first_relevant(ranked, relevant):
    """1-based rank of the first relevant document; None if it was missed."""
    return next((i + 1 for i, d in enumerate(ranked) if relevant.get(d, 0) > 0), None)


def pool(queries, run, decisions, depth=DEPTH):
    """Answerable base questions retrieval did not rank first, worst first
    (missed, then rank 10 down to 2), each with the unjudged documents
    ranked above its first relevant one; those already pooled are done."""
    out = []
    for q in queries:
        if not is_base(q) or not any(g > 0 for g in q["relevant"].values()):
            continue
        r = decisions.get(q["id"])
        if r is not None and "grades" in r and matches(r, q["text"]):
            continue
        ranked = run.get(q["id"], [])
        rank = first_relevant(ranked, q["relevant"])
        above = ranked[:depth] if rank is None else ranked[:min(rank - 1, depth)]
        candidates = [d for d in above if d not in q["relevant"]]
        if candidates:
            out.append((math.inf if rank is None else rank, q, candidates))
    out.sort(key=lambda t: (-t[0], t[1]["id"]))
    return [(None if r == math.inf else r, q, c) for r, q, c in out]


def sample(queries, n, seed=SEED):
    """A fixed sample of the base questions, single-page and multi-hop in
    their shares: the same questions for every reviewer and every rerun."""
    rng = random.Random(seed)
    base = sorted((q for q in queries if is_base(q)), key=lambda q: q["id"])
    hops = [q for q in base if q["id"].startswith("hop:")]
    single = [q for q in base if not q["id"].startswith("hop:")]
    n = min(n, len(base))
    n_hops = round(n * len(hops) / max(1, len(base)))
    picked = rng.sample(single, n - n_hops) + rng.sample(hops, n_hops)
    return sorted(picked, key=lambda q: q["id"])


def wilson(k, n, z=1.96):
    """The 95% Wilson interval of k in n: sound at small n and at 0."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def words(text):
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 3 and w not in STOP}


def anchor(paragraphs, question):
    """The paragraph most like the question by shared words, the first of
    equals: where a reader checking the question starts."""
    want = words(question)
    scores = [len(words(p) & want) for p in paragraphs]
    return max(range(len(paragraphs)), key=lambda i: (scores[i], -i)) if paragraphs else 0


def stats(corpus, queries, decisions):
    """The review's numbers, as lines to quote."""
    by_id = {q["id"]: q for q in queries if is_base(q)}
    # Only the random sample estimates noise: a question rejected while
    # pooling was picked for ranking badly, and would bias the rate.
    qa = [r for r in decisions.values() if r.get("qa")]
    rejected = sum(r["verdict"] == "reject" for r in qa)
    edited = sum(r["verdict"] == "edit" for r in qa)
    low, high = wilson(rejected, len(qa))
    pooled = [r for r in decisions.values() if "grades" in r]
    added = [sum(g > 0 for g in r["grades"].values()) for r in pooled]
    answers = sum(any(g == 2 for g in r["grades"].values()) for r in pooled)
    stale = [i for i, r in decisions.items()
             if r.get("verdict") != "reject" and (i not in by_id or not matches(r, by_id[i]["text"]))]
    lines = [f"{corpus}: {len(decisions)} decisions",
             f"QA: {len(qa)} read, {rejected} rejected, {edited} rewritten; "
             f"noise rate {rejected / max(1, len(qa)):.3f} (95% CI {low:.3f}-{high:.3f})",
             f"Pool: {len(pooled)} questions judged, {sum(added)} documents added "
             f"({sum(added) / max(1, len(pooled)):.2f} a question); "
             f"{answers} questions had another document that answers them"]
    if stale:
        lines.append(f"Stale (question gone or regenerated): {', '.join(sorted(stale))}")
    return lines


# The terminal. Everything above is the review's rules, tested; below is
# only how a person sees them and answers.

KEYS = {"pool": "0 not relevant  1 context  2 answers  Tab source  r reject question",
        "qa": "y keep  r reject  e rewrite  Tab other page"}
COMMON = "j/k PgUp/PgDn scroll  s skip  n note  u undo  q quit"


class Corpus:
    """The pages a suite is asked over, read from the corpus it names."""

    def __init__(self, suite_path, suite):
        manifest = (Path(suite_path).resolve().parent / suite["corpus"]).resolve()
        docs = json.loads(manifest.read_text(encoding="utf-8"))["documents"]
        self.path = {d.get("key") or d["id"]: manifest.parent / d["path"] for d in docs}

    def text(self, key):
        p = self.path.get(key)
        return p.read_text(encoding="utf-8") if p else f"({key}: not in the corpus)"


def wrap(text, width):
    """Lines of at most `width`, and the line each paragraph starts on."""
    import textwrap
    lines, starts = [], []
    for para in text.split("\n\n"):
        starts.append(len(lines))
        for line in para.split("\n"):
            lines.extend(textwrap.wrap(line, width) or [""])
        lines.append("")
    return lines, starts


class Screen:
    def __init__(self, scr):
        import curses
        self.c, self.scr = curses, scr
        curses.curs_set(0)
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_YELLOW, -1)
        self.mark = curses.color_pair(1) | curses.A_BOLD

    def put(self, y, x, text, attr=0):
        h, w = self.scr.getmaxyx()
        if 0 <= y < h and x < w:
            try:
                self.scr.addstr(y, x, text[:w - x - 1], attr)
            except self.c.error:
                pass

    def draw(self, header, body, footer, highlight, scroll):
        """Header lines, then the scrollable body with the question's words
        marked, then the keys. Returns how far the body may scroll."""
        self.scr.erase()
        h, w = self.scr.getmaxyx()
        y = 0
        for text, attr in header:
            for line in wrap(text, w - 2)[0][:-1]:
                self.put(y, 0, line, attr)
                y += 1
        self.put(y, 0, "─" * (w - 1), self.c.A_DIM)
        lines, _ = body
        room = max(1, h - y - 3)
        for i, line in enumerate(lines[scroll:scroll + room]):
            x = 0
            for token in re.split(r"(\w+)", line):
                self.put(y + 1 + i, x, token, self.mark if token.lower() in highlight else 0)
                x += len(token)
        self.put(h - 2, 0, footer[0], self.c.A_REVERSE)
        self.put(h - 1, 0, footer[1], self.c.A_DIM)
        self.scr.refresh()
        return max(0, len(lines) - room)

    def ask(self, label, initial=""):
        """A line of text from the bottom row; None if Esc."""
        self.c.curs_set(1)
        text, at = list(initial), len(initial)
        while True:
            h, w = self.scr.getmaxyx()
            shown = "".join(text)
            start = max(0, len(label) + at - w + 2)
            self.scr.move(h - 1, 0)
            self.scr.clrtoeol()
            self.put(h - 1, 0, (label + shown)[start:])
            self.scr.move(h - 1, min(w - 2, len(label) + at - start))
            k = self.scr.get_wch()
            if k in ("\n", "\r", self.c.KEY_ENTER):
                self.c.curs_set(0)
                return shown.strip()
            if k == "\x1b":
                self.c.curs_set(0)
                return None
            if k in (self.c.KEY_BACKSPACE, "\x7f", "\b") and at:
                at -= 1
                del text[at]
            elif k == self.c.KEY_DC and at < len(text):
                del text[at]
            elif k == self.c.KEY_LEFT:
                at = max(0, at - 1)
            elif k == self.c.KEY_RIGHT:
                at = min(len(text), at + 1)
            elif k == self.c.KEY_HOME:
                at = 0
            elif k == self.c.KEY_END:
                at = len(text)
            elif isinstance(k, str) and k.isprintable():
                text.insert(at, k)
                at += 1


def session(scr, job, items, corpus, english, decisions, name, evidence):
    """Shows `items` one at a time until they are done or the reviewer quits.
    Each is (rank, question, documents to show): for pool, the candidates
    to grade; for qa, the question's own pages."""
    ui = Screen(scr)
    history = []  # (index, question id, its record before), for undo
    i = 0
    while 0 <= i < len(items):
        rank, q, docs = items[i]
        qid, en = q["id"], english.get(q["id"], q["text"])
        grades, note, page, scroll = {}, None, 0, None
        highlight = words(en) | words(q["text"])
        while True:
            showing = docs[page] if job == "qa" else (docs[len(grades)] if page == 0 else
                                                      next(iter(q["relevant"])))
            passage = next((p["text"] for p in evidence.get(qid, []) if p["doc"] == showing), None)
            text = passage or corpus.text(showing)
            h, w = scr.getmaxyx()
            body = wrap(text, w - 2)
            if scroll is None:
                at = anchor(text.split("\n\n"), en) if passage is None else 0
                scroll = max(0, body[1][at] - 1)
            where = ("missed" if rank is None else f"first relevant at {rank}") if job == "pool" else \
                "multi-hop" if qid.startswith("hop:") else "single page"
            header = [(f"{job} {i + 1}/{len(items)}  {qid}  {where}  [{name}]", ui.c.A_DIM),
                      (q["text"], ui.c.A_BOLD)]
            if en != q["text"]:
                header.append((f"EN: {en}", 0))
            judged = ", ".join(f"{d} ({g})" for d, g in q["relevant"].items())
            if job == "pool":
                header.append((f"judged: {judged}", ui.c.A_DIM))
                label = (f"candidate {len(grades) + 1}/{len(docs)}: {showing}" if page == 0
                         else f"source: {showing}")
            else:
                label = f"page {page + 1}/{len(docs)}: {showing}"
            header.append((label + ("  (passage that ranked it)" if passage else ""), ui.c.A_BOLD))
            if note:
                header.append((f"note: {note}", ui.c.A_DIM))
            limit = ui.draw(header, body, (KEYS[job], COMMON), highlight, scroll)
            k = scr.get_wch()
            room = max(1, h - len(header) - 4)
            if k in ("j", ui.c.KEY_DOWN):
                scroll = min(limit, scroll + 1)
            elif k in ("k", ui.c.KEY_UP):
                scroll = max(0, scroll - 1)
            elif k in (" ", ui.c.KEY_NPAGE):
                scroll = min(limit, scroll + room)
            elif k in ("b", ui.c.KEY_PPAGE):
                scroll = max(0, scroll - room)
            elif k == "\t":
                page = (page + 1) % (len(docs) if job == "qa" else 2)
                scroll = None
            elif k == "n":
                note = ui.ask("note: ", note or "") or note
            elif k == "q":
                return
            elif k == "s":
                i += 1
                break
            elif k == "u":
                if grades:
                    grades.popitem()
                    page, scroll = 0, None
                elif history:
                    i, back, before = history.pop()
                    if before is None:
                        decisions.pop(back, None)
                    else:
                        decisions[back] = before
                    save(name, decisions)
                    break
            else:
                record = None
                if job == "pool" and k in ("0", "1", "2"):
                    grades[showing] = int(k)
                    page, scroll = 0, None
                    if len(grades) == len(docs):
                        record = {"grades": grades}
                elif k == "r":
                    reason = ui.ask("reject, why: ")
                    if reason is not None:
                        record = {"verdict": "reject", "note": reason or note}
                        record.update({"qa": True} if job == "qa" else {"grades": {}})
                elif job == "qa" and k == "y":
                    record = {"verdict": "keep", "qa": True}
                elif job == "qa" and k == "e":
                    text = ui.ask("rewrite: ", en)
                    if text and text != en:
                        record = {"verdict": "edit", "text": text, "qa": True}
                if record is not None:
                    before = decisions.get(qid)
                    kept = dict(before) if before and matches(before, en) else {}
                    if note and "note" not in record:
                        record["note"] = note
                    decisions[qid] = {**kept, **record, "sha": kept.get("sha", sha(en))}
                    history.append((i, qid, before))
                    save(name, decisions)
                    i += 1
                    break


def main(argv):
    usage = __doc__.split("\n\n")[1]
    if not argv or argv[0] not in ("pool", "qa", "stats"):
        sys.exit(usage)
    if argv[0] == "stats":
        if len(argv) != 2:
            sys.exit(usage)
        suite = json.loads((Path(__file__).resolve().parent / f"{argv[1]}.en.json").read_text())
        print("\n".join(stats(argv[1], suite["queries"], load(argv[1]))))
        return
    suite_path = Path(argv[1])
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    name = corpus_of(suite)
    en_path = suite_path.parent / f"{name}.en.json"
    english = {q["id"]: q["text"] for q in json.loads(en_path.read_text(encoding="utf-8"))["queries"]} \
        if en_path.exists() else {}
    decisions = load(name)
    evidence = {}
    if argv[0] == "pool":
        if len(argv) not in (3, 4):
            sys.exit(usage)
        run = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        if len(argv) == 4:
            evidence = json.loads(Path(argv[3]).read_text(encoding="utf-8"))
        # Chosen by the English question, which decisions belong to; shown
        # as the suite asks it.
        items = pool([{**q, "text": english.get(q["id"], q["text"])} for q in suite["queries"]],
                     run, decisions)
        by_id = {q["id"]: q for q in suite["queries"]}
        items = [(r, by_id[q["id"]], c) for r, q, c in items]
    else:
        n = int(argv[argv.index("--n") + 1]) if "--n" in argv else 100
        items = [(None, q, list(q["relevant"])) for q in sample(suite["queries"], n)
                 if not ((r := decisions.get(q["id"])) and r.get("qa")
                         and matches(r, english.get(q["id"], q["text"])))]
    if not items:
        print(f"nothing left to review: {len(decisions)} decisions in "
              f"{REVIEWS / (name + '.json')}", file=sys.stderr)
        return
    import curses
    os.environ.setdefault("ESCDELAY", "25")  # Esc cancels at once, not after a second
    curses.wrapper(session, argv[0], items, Corpus(suite_path, suite), english, decisions,
                   name, evidence)
    print("\n".join(stats(name, json.loads(en_path.read_text())["queries"], decisions)
                    if en_path.exists() else []), file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
