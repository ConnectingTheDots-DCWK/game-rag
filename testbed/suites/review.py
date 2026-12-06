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
  kept, rejected or rewritten; a multi-hop question is kept as needing
  both pages, or as answered by one alone. The share rejected is the
  suite's noise rate, which `stats` reports with its interval. Once judges have checked
  the questions, the ones they flag follow the sample.

Local models can do most of it first (judge.py): two judges grade the
pool and check every question. A person then sees only what they dispute
or flag, and a fixed random audit, shown blind, that measures how far
their grades can be trusted. Their pool grades reach a suite only once the
audit is complete and their consensus agrees with the person (weighted
kappa at least 0.6); their QA checks only ever flag a question for a
person, never reject one.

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
# The judges, in order: a family other than the questions' writer first,
# then one of its lineage; each is measured against the person on its own.
JUDGES = ("gemma4:31b", "qwen3.8:27b")
POOL_AUDIT = 0.25  # share of pooled questions a person grades blind
KAPPA = 0.6  # agreement the judges' consensus needs before it is applied
MIN_AUDIT = 20  # audit documents a person must grade before it is measured
JUDGE_CACHE = ROOT / ".cache" / "judge"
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


def save_record(corpus, qid, record):
    """One decision, merged into the file as it is on disk now, so the
    terminal and a judging run writing at once lose nothing of each
    other's."""
    decisions = load(corpus)
    if record is None:
        decisions.pop(qid, None)
    else:
        decisions[qid] = record
    save(corpus, decisions)


def picked(key, share, seed=SEED):
    """A stable choice by hash: the same whatever else is in the file."""
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < share


def audited(qid):
    return picked(qid, POOL_AUDIT)


def consensus(record, doc, judges=JUDGES):
    """The grade every judge gave `doc` with a quote that checked out; None
    if one is missing, invalid (null) or differs."""
    js = record.get("judged", {})
    grades = [js.get(m, {}).get("grades", {}).get(doc) for m in judges]
    return grades[0] if grades[0] in (0, 1, 2) and all(g == grades[0] for g in grades) else None


def machine(record, doc):
    """The grade the models give `doc`: the judges' consensus, or where
    they dispute it, the grade a stronger model settled on; None if
    neither."""
    agreed = consensus(record, doc)
    return agreed if agreed is not None else \
        record.get("settled", {}).get("grades", {}).get(doc)


def judged_docs(record):
    docs = []
    for j in record.get("judged", {}).values():
        docs += [d for d in j.get("grades", {}) if d not in docs]
    return docs


def one_page(record, judges=JUDGES):
    """For a multi-hop question, the page that alone answers it: a person's
    call if they made one, else the page every judge named with a quote
    from it. None if it needs both pages or the judges differ."""
    if "answers" in record:
        return None if record["answers"] == "both" else record["answers"]
    js = [record.get("judged", {}).get(m, {}) for m in judges]
    if not all(j.get("answerable") is True for j in js):
        return None
    pages = {j.get("answers") for j in js}
    return pages.pop() if len(pages) == 1 and "both" not in pages else None


def flagged(record, judges=JUDGES):
    """Whether the judges doubt the question: one says its page does not
    answer it or quoted what is not there (null), or, multi-hop, they do
    not name the same page answering, or "both"."""
    js = [record.get("judged", {}).get(m, {}) for m in judges]
    if not any("answerable" in j for j in js):
        return False
    if any(j.get("answerable") is not True for j in js):
        return True
    pages = [j["answers"] for j in js if "answers" in j]
    return None in pages or len(set(pages)) > 1


def merge_judged(decisions, qid, text, model, outcome):
    """A judge's outcome on a question, added to its record; False, and
    nothing added, if the record belongs to other text."""
    record = decisions.get(qid)
    if record is not None and not matches(record, text):
        return False
    record = dict(record or {"sha": sha(text)})
    judged = {m: dict(j) for m, j in record.get("judged", {}).items()}
    mine = judged.setdefault(model, {})
    if "grades" in outcome:
        mine["grades"] = {**mine.get("grades", {}), **outcome["grades"]}
    else:
        # A QA outcome replaces the last one whole: a field the new prompt
        # no longer asks for must not linger.
        judged[model] = mine = {k: v for k, v in mine.items() if k == "grades"}
    mine.update({k: v for k, v in outcome.items() if k != "grades"})
    record["judged"] = judged
    decisions[qid] = record
    return True


def weighted_kappa(pairs, k=3):
    """Cohen's kappa with linear weights over grades 0..k-1: agreement
    beyond chance, where 2 against 1 is half a disagreement."""
    n = len(pairs)
    if n == 0:
        return 0.0
    w = lambda i, j: 1 - abs(i - j) / (k - 1)
    po = sum(w(a, b) for a, b in pairs) / n
    pa = [sum(a == i for a, _ in pairs) / n for i in range(k)]
    pb = [sum(b == j for _, b in pairs) / n for j in range(k)]
    pe = sum(w(i, j) * pa[i] * pb[j] for i in range(k) for j in range(k))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def audit_pairs(decisions, judge=None):
    """(person's grade, models' grade) over the audit's documents: the
    models' grade as applied (`machine`), or one judge's own grades."""
    pairs = []
    for qid, r in decisions.items():
        if not audited(qid) or "judged" not in r or r.get("verdict") == "reject":
            continue
        for d, g in r.get("grades", {}).items():
            m = machine(r, d) if judge is None else \
                r["judged"].get(judge, {}).get("grades", {}).get(d)
            if m in (0, 1, 2):
                pairs.append((g, m))
    return pairs


def gate(decisions, minimum=MIN_AUDIT):
    """Whether the models' pool grades may be applied, and why: only once a
    person has graded at least `minimum` audit documents and the models'
    grades agree with theirs. Not the whole audit: reading lore one does
    not know is slow, and a person stops long before; the reason says how
    small the sample is."""
    audit = {q: r for q, r in decisions.items()
             if audited(q) and judged_docs(r) and r.get("verdict") != "reject"}
    if not audit:
        return False, "no judged question in the audit yet"
    total = sum(len(judged_docs(r)) for r in audit.values())
    graded = sum(d in r.get("grades", {}) for r in audit.values() for d in judged_docs(r))
    if graded < minimum:
        return False, f"{graded} of the {minimum} audit documents needed are graded"
    pairs = audit_pairs(decisions)
    k = weighted_kappa(pairs)
    said = (f"kappa {k:.2f} on {len(pairs)} audit documents a person graded, "
            f"of {total} in the audit")
    if k < KAPPA:
        return False, f"{said}, below {KAPPA}"
    return True, said


def matches(record, text):
    """Whether a decision was made on this question: the text it was made
    on, or the text it rewrote that one to."""
    return record.get("sha") == sha(text) or record.get("text") == text


def apply(queries, decisions, judges=False):
    """The base questions with their decisions applied, in order: rejected
    ones dropped, rewritten ones rewritten, pooled grades added to their
    judgements; with `judges`, the models' grades too (`machine`), a
    person's grade overriding them. A multi-hop question one page answers (`one_page`) keeps
    that page at 2 and the other drops to 1: it no longer counts as
    multi-hop. Returns (queries, ids rewritten, applied, stale): a
    decision whose question is gone or was regenerated is stale and changes
    nothing."""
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
        grades = {d: g for d in judged_docs(r) if (g := machine(r, d)) is not None} \
            if judges else {}
        grades.update(r.get("grades", {}))
        added = {d: g for d, g in grades.items() if g > 0 and d not in q["relevant"]}
        if added:
            q["relevant"] = {**q["relevant"], **added}
        # The judges read the question as generated; on a rewrite only a
        # person's call stands.
        alone = one_page(r) if q["id"] not in edited else r.get("answers")
        pair = q["id"].removeprefix("hop:").split("+") if q["id"].startswith("hop:") else []
        if alone in pair:
            # Only the other page of the pair drops: a page the pool added
            # keeps its grade.
            q["relevant"] = {d: (1 if d in pair and d != alone else g)
                             for d, g in q["relevant"].items()}
        out.append(q)
    return out, edited, len(applied), sorted(set(decisions) - applied)


def first_relevant(ranked, relevant):
    """1-based rank of the first relevant document; None if it was missed."""
    return next((i + 1 for i, d in enumerate(ranked) if relevant.get(d, 0) > 0), None)


def candidates(q, ranked, depth=DEPTH):
    """The documents ranked above a question's first relevant one, not yet
    judged in the suite; with its rank (None if missed)."""
    rank = first_relevant(ranked, q["relevant"])
    above = ranked[:depth] if rank is None else ranked[:min(rank - 1, depth)]
    return rank, [d for d in above if d not in q["relevant"]]


def pool(queries, run, decisions, depth=DEPTH):
    """Answerable base questions retrieval did not rank first, worst first
    (missed, then rank 10 down to 2), each with the documents ranked above
    its first relevant one that a person still has to grade, and whether it
    is shown blind. Once judges have graded a question, that is only what
    they dispute, unless it is in the audit: then all of it, blind."""
    out = []
    for q in queries:
        if not is_base(q) or not any(g > 0 for g in q["relevant"].values()):
            continue
        r = decisions.get(q["id"])
        r = r if r is not None and matches(r, q["text"]) else {}
        if r.get("verdict") == "reject":
            continue
        rank, docs = candidates(q, run.get(q["id"], []), depth)
        human = r.get("grades", {})
        blind = "judged" in r and audited(q["id"])
        show = [d for d in docs if d not in human
                and (blind or "judged" not in r or machine(r, d) is None)]
        if show:
            out.append((math.inf if rank is None else rank, q, show, blind))
    out.sort(key=lambda t: (-t[0], t[1]["id"]))
    return [(None if r == math.inf else r, q, c, b) for r, q, c, b in out]


def qa_queue(queries, decisions, n):
    """The questions a person still has to read: the fixed sample, which is
    the audit and is shown blind, then any other a judge flagged."""
    out = []
    in_sample = {q["id"] for q in sample(queries, n)}
    for q in sorted((q for q in queries if is_base(q)),
                    key=lambda q: (q["id"] not in in_sample, q["id"])):
        r = decisions.get(q["id"], {})
        if r.get("qa") and matches(r, q["text"]):
            continue
        if q["id"] in in_sample:
            out.append((q, True))
        elif flagged(r) and matches(r, q["text"]):
            out.append((q, False))
    return out


def examples(decisions, sample_ids, job):
    """A person's decisions a judge may learn from: never the audit's, which
    measure the judge, so a judge is never graded on its own examples."""
    if job == "pool":
        return [(q, d, g) for q, r in sorted(decisions.items()) if not audited(q)
                for d, g in r.get("grades", {}).items()]
    return [(q, r) for q, r in sorted(decisions.items())
            if r.get("qa") and q not in sample_ids]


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
    # pooling was picked for ranking badly, and would bias the rate; a
    # model's ruling is not a person's reading.
    qa = [r for r in decisions.values() if r.get("qa") and "by" not in r]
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
    judged = {q: r for q, r in decisions.items() if "judged" in r}
    pool_judged = {q: r for q, r in judged.items() if judged_docs(r)}
    if pool_judged:
        docs = [(r, d) for r in pool_judged.values() for d in judged_docs(r)]
        agreed = sum(consensus(r, d) is not None for r, d in docs)
        is_open, why = gate(decisions)
        kappas = [f"{m} {weighted_kappa(audit_pairs(decisions, m)):.2f}" for m in JUDGES]
        lines.append(f"Judges, pool: {len(docs)} documents of {len(pool_judged)} questions; "
                     f"agreed on {agreed} ({agreed / len(docs):.0%}); applied: "
                     f"{'yes' if is_open else 'no'}, {why}")
        lines.append(f"Judges against the person on the audit (weighted kappa): {', '.join(kappas)}")
        for m in sorted({r["settled"]["by"] for r in pool_judged.values() if "settled" in r}):
            mine = [g for r in pool_judged.values() if r.get("settled", {}).get("by") == m
                    for g in r["settled"]["grades"].values()]
            lines.append(f"Pool disputes settled by {m}: {len(mine)} documents, "
                         f"{', '.join(f'{mine.count(g)} graded {g}' for g in (2, 1, 0))}")
    qa_judged = {q: r for q, r in judged.items()
                 if any("answerable" in j for j in r["judged"].values())}
    if qa_judged:
        flags = sum(flagged(r) for r in qa_judged.values())
        read = [r for r in qa_judged.values() if r.get("qa") and "by" not in r]
        rejects = [r for r in read if r["verdict"] == "reject"]
        caught = sum(flagged(r) for r in rejects)
        lines.append(f"Judges, QA: {len(qa_judged)} questions checked, {flags} flagged "
                     f"({flags / len(qa_judged):.1%}); of {len(rejects)} the person rejected, "
                     f"{caught} were flagged")
        hops = {q: r for q, r in qa_judged.items() if q.startswith("hop:")}
        if hops:
            judges_only = {q: {k: v for k, v in r.items() if k != "answers"}
                           for q, r in hops.items()}
            alone = sum(one_page(r) is not None for r in judges_only.values())
            both = sum(not flagged(r) and one_page(r) is None for r in judges_only.values())
            called = [(r["answers"], one_page(judges_only[q]) or
                       ("both" if not flagged(judges_only[q]) else None))
                      for q, r in hops.items() if "answers" in r and "by" not in r]
            same = sum(a == b for a, b in called)
            lines.append(f"Judges, multi-hop: of {len(hops)}, one page answers {alone} "
                         f"(no longer counted as multi-hop), both needed {both}, "
                         f"disputed {len(hops) - alone - both}; the person agreed on "
                         f"{same} of {len(called)}")
    by = sorted({r["by"] for r in decisions.values() if "by" in r})
    for m in by:
        mine = [r for r in decisions.values() if r.get("by") == m]
        lines.append(f"Settled by {m}, not a person: {len(mine)}; "
                     f"{sum(r['verdict'] == 'reject' for r in mine)} rejected, "
                     f"{sum(r.get('answers') == 'both' for r in mine)} need both pages, "
                     f"{sum(r.get('answers') not in (None, 'both') for r in mine)} one page")
    if stale:
        lines.append(f"Stale (question gone or regenerated): {', '.join(sorted(stale))}")
    return lines


# The terminal. Everything above is the review's rules, tested; below is
# only how a person sees them and answers.

KEYS = {"pool": "0 not relevant  1 context  2 answers  Tab source  r reject question",
        "qa": "y keep  r reject  e rewrite  Tab other page",
        "hop": "y keep, needs both  1/2 keep, page 1/2 answers alone  r reject  e rewrite  "
               "Tab other page"}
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


def said(job, reply):
    """A judge's reply, as a line beside the text it judged."""
    if not isinstance(reply, dict):
        return "no usable reply"
    if job == "pool":
        return f"grade {reply.get('grade')}: “{reply.get('quote', '')}”"
    verdict = "answers it" if reply.get("answerable") else "says the page does not answer"
    both = {"BOTH": ", needs both pages", "FIRST": ", page 1 answers alone",
            "SECOND": ", page 2 answers alone"}.get(reply.get("pages"), "")
    return f"{verdict}{both}: {reply.get('answer', '')} — “{reply.get('quote', '')}”"


def session(scr, job, items, corpus, english, decisions, name, evidence, replies):
    """Shows `items` one at a time until they are done or the reviewer quits.
    Each is (rank, question, documents to show, blind): for pool, the
    candidates to grade; for qa, the question's own pages. The judges'
    replies are shown beside what they dispute or flag, never beside the
    audit, which is shown blind so that it measures them."""
    ui = Screen(scr)
    history = []  # (index, question id, its record before), for undo
    i = 0
    while 0 <= i < len(items):
        rank, q, docs, blind = items[i]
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
            header.append((label + ("  (passage that ranked it)" if passage else "")
                           + ("  [audit: judges hidden]" if blind else ""), ui.c.A_BOLD))
            if not blind:
                for m in JUDGES:
                    reply = replies.get(qid, {}).get(m, {})
                    target = "qa" if job == "qa" else showing
                    if target in reply:
                        header.append((f"{m} {said(job, reply[target])}", 0))
            if note:
                header.append((f"note: {note}", ui.c.A_DIM))
            hop = job == "qa" and qid.startswith("hop:")
            limit = ui.draw(header, body, (KEYS["hop" if hop else job], COMMON), highlight, scroll)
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
                    save_record(name, back, before)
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
                    if hop:
                        record["answers"] = "both"
                elif hop and k in ("1", "2") and int(k) <= len(docs):
                    record = {"verdict": "keep", "qa": True, "answers": docs[int(k) - 1]}
                elif job == "qa" and k == "e":
                    text = ui.ask("rewrite: ", en)
                    if text and text != en:
                        record = {"verdict": "edit", "text": text, "qa": True}
                if record is not None:
                    # As on disk now: a judging run may have written since.
                    before = load(name).get(qid)
                    kept = dict(before) if before and matches(before, en) else {}
                    if note and "note" not in record:
                        record["note"] = note
                    if "grades" in record:
                        record["grades"] = {**kept.get("grades", {}), **record["grades"]}
                    if "verdict" in record:
                        # A person's verdict replaces a model's ruling whole.
                        kept.pop("by", None)
                        if "answers" not in record:
                            kept.pop("answers", None)
                    decisions[qid] = {**kept, **record, "sha": kept.get("sha", sha(en))}
                    history.append((i, qid, before))
                    save_record(name, qid, decisions[qid])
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
        items = [(r, by_id[q["id"]], c, b) for r, q, c, b in items]
    else:
        n = int(argv[argv.index("--n") + 1]) if "--n" in argv else 100
        by_id = {q["id"]: q for q in suite["queries"]}
        queue = qa_queue([{**q, "text": english.get(q["id"], q["text"])} for q in suite["queries"]],
                         decisions, n)
        items = [(None, by_id[q["id"]], list(q["relevant"])[:2], b) for q, b in queue]
    path = JUDGE_CACHE / f"{name}.replies.json"
    replies = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not items:
        print(f"nothing left to review: {len(decisions)} decisions in "
              f"{REVIEWS / (name + '.json')}", file=sys.stderr)
        return
    import curses
    os.environ.setdefault("ESCDELAY", "25")  # Esc cancels at once, not after a second
    curses.wrapper(session, argv[0], items, Corpus(suite_path, suite), english, decisions,
                   name, evidence, replies)
    print("\n".join(stats(name, json.loads(en_path.read_text())["queries"], load(name))
                    if en_path.exists() else []), file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
