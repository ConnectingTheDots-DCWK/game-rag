"""When each UESP page's subject is true in the world: the intervals the
temporal suite (`uesp.time.en`) is graded on, and the derived manifest it
is baked from.

    python3 -I testbed/suites/timeline.py annotate [--model M ...]
    python3 -I testbed/suites/timeline.py review
    python3 -I testbed/suites/timeline.py show [KEY ...]
    python3 -I testbed/suites/timeline.py check KEY "INTERVAL"
    python3 -I testbed/suites/timeline.py decide FILE --by DECIDER
    python3 -I testbed/suites/timeline.py stats
    python3 -I testbed/suites/timeline.py manifest [--valid]
    python3 -I testbed/suites/timeline.py suite

A page's interval is when what it is chiefly about holds: a ruler's reign,
an office's tenure, a war or event from start to end, a dynasty's or
state's rule, an organisation from founding to end, an in-world book from
its writing. `to` is exclusive and either end may be open. A page whose
sections are each about a different time (a hold's history by era) gives
those sections periods of their own. A page whose text dates nothing is
valid at every time and is not asked about.

- annotate: each judge (review.JUDGES, through Ollama) reads every dated
  page and proposes its interval and periods. Every date must be written,
  as the corpus writes it (`3E 433`, eras.py), inside a sentence the judge
  quotes, and every quote must be on the page: a proposal that fails any
  check is invalid (null) and goes to a person as a dispute.
- review: a person sees every page, the ones the judges agree on first,
  and confirms, picks one judge, edits or marks it timeless.
- show: a page as a reviewer away from the terminal needs it: its text's
  path, its sections, each judge's proposal and quotes; with no key, every
  page still to decide.
- check: whether an interval typed for a page reads, and how.
- decide: a batch of decisions, one JSON object a line, `{"key": ...,
  "interval": ...}`, the interval as review's edit takes it or
  `timeless`. Each is marked `by` its decider; a page already decided is
  never overwritten.
- stats: how many pages each judge dated, how many they agree on, how many
  are decided and by whom.
- suite: writes uesp.time.en. For each group of groups/uesp.time.json,
  pages that answer one question at different times, it asks at two
  moments inside each member's interval (one if it is short): the member
  true then is grade 2, members that have ended 0, and every page that
  has not begun is `future`. The question is worded by the local model
  without a name or a date, since the moment is the query's `now`; a
  group's wordings take turns. These are `now:` questions. The `past:`
  ones are uesp.en's single-page questions about a page that has ended,
  asked at a moment after its end, so a filter is seen not to hide the
  past. The corpus is the derived manifest. It names any question more
  than one member answers, since a group's members should take turns.
- manifest: the bake manifest of the corpus with each reviewed interval's
  start as the document's `story_time`, for the story term alone (the
  ADR's run 2); with --valid, its `valid` and `periods` as well.

Proposals and decisions hold years and section headings, never corpus
text, and are committed in testbed/reviews/uesp.time.json; replies, which
quote the corpus, stay in .cache/judge/.
"""

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eras  # noqa: E402  (beside this file; -I leaves it off the path)
import generate  # noqa: E402
import review  # noqa: E402

VERSION = 1  # of the prompt below; a change asks every page again
CORPUS = "uesp"
NAME = "uesp.time"
SOURCE = review.ROOT / ".cache" / "corpora" / "uesp" / "manifest.en-US.json"
DERIVED = SOURCE.with_name("manifest.time.en-US.json")
PAGE_WORDS = 3500  # fits the judges' 8,192-token context with the prompt
# Typed as well as read, so plain ASCII: `...` an open end, ` - ` between
# the ends. The typographic forms (`…`, `–`, `—`) are read too.
OPEN = "..."
OPENS = (OPEN, "…", "")
NOT_ASKED = "not asked"

ANNOTATE = (
    "You date encyclopedia pages about the Elder Scrolls' world. Dates are written as an era and "
    "a year: `1E 2920`, `2E 582`, `3E 433`, `4E 201`, and `ME 2500` before the First Era.\n\n"
    "Give the span when what the page is chiefly about holds in the world: a ruler's reign, an "
    "office-holder's tenure, a war's or event's start and end, a dynasty's or state's rule, an "
    "organisation from founding to its end, an era's start and end, an in-world book from when "
    "it was written. `from` is when it begins and `to` when it ends; leave either null if the "
    "page does not say, or if it has not ended. For every date you give, copy word for word one "
    "sentence of the page that writes that date in this era-and-year form; a date the page does "
    "not write that way must stay null.\n\n"
    "If the page's own sections each cover a different time (for example a city's history by "
    "era), also give `periods`: one per such section, named by its heading exactly as listed, "
    "with its own dates and sentences. Most pages have none.\n\n"
    "If the page's subject is not bound to a time (a creature, a place described across all "
    "eras, a language), answer `dated: false`.")
SPAN = {"type": "object", "properties": {
    "from": {"type": ["string", "null"]}, "from_quote": {"type": ["string", "null"]},
    "to": {"type": ["string", "null"]}, "to_quote": {"type": ["string", "null"]}},
    "required": ["from", "from_quote", "to", "to_quote"]}
SCHEMA = {"type": "object", "properties": {
    "dated": {"type": "boolean"}, **SPAN["properties"],
    "periods": {"type": "array", "items": {
        "type": "object",
        "properties": {"heading": {"type": "string"}, **SPAN["properties"]},
        "required": ["heading", *SPAN["required"]]}}},
    "required": ["dated", *SPAN["required"], "periods"]}


def headings(text):
    """A page's section headings, without their marks, in order."""
    return [m.group(1).strip() for m in re.finditer(r"^#{2,6}\s+(.+?)\s*#*$", text, re.M)]


def dates(text):
    """Whether `text` writes a date at all: a page that does not is valid at
    every time, and no judge is asked about it."""
    return eras.DATE.search(text) is not None


def span(reply, text):
    """`{from, to}` from one reply's dates, each written inside its own quote
    and that quote on the page; None if any check fails or the span ends
    before it begins."""
    out = {}
    for end in ("from", "to"):
        date, quote = reply.get(end), reply.get(f"{end}_quote")
        if date is None:
            out[end] = None
            continue
        year = eras.parse(date)
        if year is None or not eras.written(year, quote) or not review.verify_quote(quote, text):
            return None
        out[end] = year
    if out["from"] is not None and out["to"] is not None and out["to"] <= out["from"]:
        return None
    return out


def outcome(reply, text):
    """What one judge proposes for a page, checked: `{valid, periods}`, with
    a timeless page as an open interval; None if the reply
    is cut off or any date or quote fails, or a period names a heading the
    page does not have, or one heading twice."""
    if not isinstance(reply, dict):
        return None
    # A page bound to no time may still have sections that are.
    valid = span(reply, text) if reply.get("dated") else {"from": None, "to": None}
    if valid is None:
        return None
    periods, have = [], headings(text)
    for p in reply.get("periods") or []:
        v = span(p, text)
        if v is None or p.get("heading") not in have or any(q["heading"] == p["heading"]
                                                              for q in periods):
            return None
        periods.append({"heading": p["heading"], "valid": v})
    return {"valid": valid, "periods": periods}


def show(proposal):
    """A proposal as one line, the form a person edits: `3E 1 - 3E 433`,
    then `; Heading = from - to` per period; `...` is an open end."""
    if proposal is None:
        return "invalid"
    def one(v):
        f = OPEN if v["from"] is None else eras.format(v["from"])
        t = OPEN if v["to"] is None else eras.format(v["to"])
        return f"{f} - {t}"
    return "; ".join([one(proposal["valid"])] +
                     [f"{p['heading']} = {one(p['valid'])}" for p in proposal["periods"]])


def read(line, have):
    """The proposal a person typed in `show`'s form, or the reason it is
    not one."""
    def one(text):
        parts = re.split(r"\s+[–—-]\s+", text.strip())
        if len(parts) != 2:
            return f"`{text.strip()}` is not `from - to`"
        v = {}
        for end, part in zip(("from", "to"), parts):
            part = part.strip()
            if part in OPENS:
                v[end] = None
                continue
            v[end] = eras.parse(part)
            if v[end] is None:
                return f"`{part}` is not a date"
        if v["from"] is not None and v["to"] is not None and v["to"] <= v["from"]:
            return f"`{text.strip()}` ends before it begins"
        return v
    first, *rest = line.split(";")
    if "=" in first:
        # The page's own interval leads, so a line that starts with a period
        # was typed in the wrong order, not with a wrong date.
        return "the page's own interval comes first: `from - to; Heading = from - to`"
    valid = one(first)
    if isinstance(valid, str):
        return valid
    periods = []
    for item in rest:
        heading, eq, value = item.partition("=")
        heading = heading.strip()
        if not eq or heading not in have:
            # The title is the page, not a section: it is dated in the first
            # slot, so say where the sections a period can name are.
            sections = ", ".join(have) or "none"
            return (f"`{heading}` is not a section of the page (its sections: {sections}); "
                    "the page's own interval comes first")
        v = one(value)
        if isinstance(v, str):
            return v
        periods.append({"heading": heading, "valid": v})
    return {"valid": valid, "periods": periods}


def decided(record):
    """A person's decision on a page; None if there is none yet."""
    return record.get("decided") if isinstance(record, dict) else None


def agreed(record, judges=review.JUDGES):
    """The proposal every judge made, if they all made the same valid one."""
    js = (record or {}).get("judged", {})
    first = js.get(judges[0])
    return first if all(js.get(m) == first for m in judges) else None


def queue(decisions, keys):
    """The pages a person still has to decide: those the judges agree on
    first, since each is one key, then the rest, each part in page order."""
    todo = [k for k in keys if decided(decisions.get(k)) is None]
    return ([k for k in todo if agreed(decisions.get(k)) is not None] +
            [k for k in todo if agreed(decisions.get(k)) is None])


def earliest(chosen):
    """When the first of a decided page's text begins: its own start or a
    period's, whichever is earlier; None if part of it is valid at every
    time."""
    starts = [chosen["valid"]["from"], *(p["valid"]["from"] for p in chosen["periods"])]
    return None if None in starts else min(starts)


def future(now, decisions):
    """The pages none of whose text has begun at `now`."""
    return sorted(k for k, r in decisions.items()
                  if decided(r) is not None and earliest(decided(r)) is not None
                  and earliest(decided(r)) > now)


def moments(valid, present=eras.PRESENT):
    """When to ask about a member: a third and two thirds into its interval,
    away from the boundaries where a year's slip in the lore would flip the
    answer; its midpoint if it is too short for two. An open end is taken
    to be the corpus's present, or a century before its other end; a member
    open at both ends, or past the present, has none."""
    f, t = valid["from"], valid["to"]
    t = present + 1 if t is None else t
    f = t - 100 if f is None else f
    if valid["from"] is None and valid["to"] is None or f > present:
        return []
    t = min(t, present + 1)
    if t - f < 3:
        return [f + (t - f) // 2]
    return sorted({f + (t - f) // 3, f + 2 * (t - f) // 3})


def holds(valid, now):
    return ((valid["from"] is None or valid["from"] <= now) and
            (valid["to"] is None or now < valid["to"]))


def current(groups, decisions, wordings):
    """The `now:` questions, and the members left out because a person has
    not dated them. `wordings(group)` gives the group's question texts."""
    queries, missing = [], []
    for g in groups:
        dated = {m: decided(decisions.get(m)) for m in g["members"]}
        missing += [m for m, v in dated.items() if v is None]
        dated = {m: v["valid"] for m, v in dated.items() if v is not None}
        nows = sorted({n for v in dated.values() for n in moments(v)})
        texts = wordings(g) if nows else []
        for i, now in enumerate(nows):
            relevant = {m: 2 if holds(v, now) else 0 for m, v in dated.items()
                        if v["from"] is None or v["from"] <= now}
            if not texts:
                continue
            queries.append({"id": f"now:{g['id']}@{eras.format(now)}",
                            "text": texts[i % len(texts)], "relevant": relevant, "now": now,
                            "future": future(now, decisions)})
    return queries, missing


def shared(queries):
    """The questions more than one page answers at their `now`: a group
    whose members overlap, or one with an open start, which holds at every
    earlier moment. Fine where both pages are true then (two realms at
    once), a curation error where the lore has one answer."""
    return [q["id"] for q in queries if sum(g == 2 for g in q["relevant"].values()) > 1]


def past(queries, decisions, salt="uesp-time-past", present=eras.PRESENT):
    """The `past:` questions: each single-page question about a page that
    has ended, asked at a moment between its end and the present, chosen
    by hash. Its one page has begun by then, having ended, so nothing it
    judges relevant is in the future."""
    out = []
    for q in queries:
        if ":" in q["id"] or len(q["relevant"]) != 1:
            continue
        (page,) = q["relevant"]
        chosen = decided(decisions.get(page))
        end = chosen and chosen["valid"]["to"]
        if end is None or end > present:
            continue
        h = int(review.sha(f"{salt}:{q['id']}"), 16) / 16 ** 12
        now = end + int(h * (present - end))
        out.append({**q, "id": f"past:{q['id']}", "now": now, "future": future(now, decisions)})
    return out


def pages():
    """The corpus's pages, by key, with their text."""
    return {d["key"]: d for d in generate.manifest(SOURCE)}


def annotate(models):
    docs = pages()
    asked = [k for k, d in docs.items() if dates(d["text"])]
    print(f"{len(asked)} of {len(docs)} pages write a date", file=sys.stderr)
    replies = generate.Cache(f"{NAME}.replies", review.JUDGE_CACHE)
    for model in models:
        cache = generate.Cache(f"{NAME}.{model.replace(':', '_')}", review.JUDGE_CACHE)
        started, new, results = time.time(), 0, {}
        for n, key in enumerate(asked):
            d = docs[key]
            listed = "\n".join(f"- {h}" for h in headings(d["text"])) or "(none)"
            messages = [{"role": "system", "content": ANNOTATE},
                        {"role": "user", "content": f"# {d['title']}\n\nSection headings:\n"
                                                    f"{listed}\n\n"
                                                    f"{generate.head(d['text'], PAGE_WORDS)}"}]
            k = f"v{VERSION}:{review.sha(json.dumps(messages))}"
            new += k not in cache.data
            reply = cache.get(k, lambda: generate.ask(messages, SCHEMA, model, temperature=0,
                                                      num_predict=900))
            replies.data.setdefault(key, {})[model] = reply
            results[key] = outcome(reply, d["text"])
            rate = (time.time() - started) / max(1, new)
            print(f"\r{model}: {n + 1}/{len(asked)}, {rate:.1f} s a new page", end="",
                  file=sys.stderr)
        print(file=sys.stderr)
        replies.path.write_text(json.dumps(replies.data, indent=1, ensure_ascii=False))
        # As on disk now: a person may be reviewing while a judge runs.
        decisions = review.load(NAME)
        for key, result in results.items():
            decisions.setdefault(key, {}).setdefault("judged", {})[model] = result
        review.save(NAME, decisions)


def stats(decisions, keys, judges=review.JUDGES):
    lines = []
    for m in judges:
        got = [decisions.get(k, {}).get("judged", {}).get(m, NOT_ASKED) for k in keys]
        asked = [g for g in got if g != NOT_ASKED]
        bounded = [g for g in asked if g and (g["valid"]["from"] is not None or
                                             g["valid"]["to"] is not None)]
        lines.append(f"{m}: {len(asked)} pages judged, {len(bounded)} dated, "
                     f"{sum(g is None for g in asked)} invalid")
    agree = [k for k in keys if agreed(decisions.get(k)) is not None]
    done = [k for k in keys if decided(decisions.get(k)) is not None]
    lines.append(f"judges agree on {len(agree)} of {len(keys)}; {len(done)} decided, "
                 f"{sum(decided(decisions[k]) != agreed(decisions[k]) for k in done)}"
                 " of them otherwise than an agreement")
    # Who decided, since a batch's decisions are checked differently from a
    # person's: a record without `by` was decided at the terminal.
    deciders = {}
    for k in done:
        who = decisions[k].get("by", "a person")
        deciders[who] = deciders.get(who, 0) + 1
    lines += [f"  by {who}: {n}" for who, n in deciders.items()]
    return lines


def path(text, heading):
    """The heading path the bake matches a period by, as docling reads the
    page: its title, then each enclosing heading, down to `heading`. A
    heading the page has twice cannot be told apart, so it is refused."""
    stack, found = [], []
    for m in re.finditer(r"^(#{1,6})\s+(.+?)\s*#*$", text, re.M):
        level = len(m.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, m.group(2).strip()))
        if level > 1 and stack[-1][1] == heading:
            found.append([t for _, t in stack])
    if len(found) != 1:
        raise ValueError(f"the page has {len(found)} sections headed `{heading}`")
    return found[0]


def derived(documents, decisions, valid=False, texts=None):
    """`documents` (a bake manifest's) with each decided interval's start as
    `story_time`, and with `valid` its interval and periods too, each period
    named by its heading path in `texts`, the pages' Markdown by key."""
    out = []
    for d in documents:
        d = dict(d)
        chosen = decided(decisions.get(d.get("key")))
        if chosen is not None:
            start = chosen["valid"]["from"]
            if start is not None:
                d["story_time"] = start
            if valid:
                d["valid"] = {k: v for k, v in chosen["valid"].items() if v is not None}
                d["periods"] = [{"heading": path(texts[d["key"]], p["heading"]),
                                 "valid": {k: v for k, v in p["valid"].items() if v is not None}}
                                for p in chosen["periods"]]
        out.append(d)
    return out


def write_manifest(valid):
    m = json.loads(SOURCE.read_text(encoding="utf-8"))
    texts = {k: d["text"] for k, d in pages().items()}
    m["documents"] = derived(m["documents"], review.load(NAME), valid, texts)
    DERIVED.write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {DERIVED}", file=sys.stderr)


WORDINGS = 3
# Its own version, since the annotation's would ask every page again.
WORD_VERSION = 3
WORD = ("A player in the Elder Scrolls' world asks a character a question, in the present of "
        "the story, to learn {intent}. Write {n} different ways they might ask it, one sentence "
        "each. Each must ask for exactly what is described above, with the same noun for what "
        "is sought, and nothing broader or narrower. The answer changes over time, so never "
        "name a person, dynasty, realm, "
        "war or era that could be the answer, and never give a date or year: the question means "
        "'now'.")


def worded(texts, group):
    """The wordings that give no date and use no word of a member's name
    that the group's intent does not use itself: "Septim" gives the answer
    away, "High Rock" is what is asked about."""
    asked = set(re.findall(r"[a-z]+", group["intent"].lower()))
    names = set().union(*(generate.names(m.replace("-", " ")) for m in group["members"])) - asked
    out = []
    for t in texts or []:
        words = set(re.findall(r"[a-z]+", t.lower()))
        if not eras.DATE.search(t) and not names & words and len(t.split()) >= 5:
            out.append(t.strip())
    return out


def wordings(group, cache):
    schema = {"type": "object", "properties": {"questions": {"type": "array",
                                                             "items": {"type": "string"}}},
              "required": ["questions"]}
    messages = [{"role": "user", "content": WORD.format(intent=group["intent"], n=WORDINGS)}]
    reply = cache.get(f"v{WORD_VERSION}:{group['id']}:{review.sha(group['intent'])}",
                      lambda: generate.ask(messages, schema, generate.LORE_MODEL,
                                           temperature=0.5, num_predict=300))
    return worded((reply or {}).get("questions"), group)


def write_suite():
    decisions = review.load(NAME)
    undecided = [k for k, d in pages().items() if dates(d["text"])
                 and decided(decisions.get(k)) is None]
    if undecided:
        print(f"{len(undecided)} dated pages have no person's decision: their `future` "
              "is unknown, so anachronisms are undercounted", file=sys.stderr)
    groups = json.loads((Path(__file__).resolve().parent / "groups" / f"{NAME}.json").read_text())
    cache = generate.Cache(NAME)
    now_qs, missing = current(groups, decisions, lambda g: wordings(g, cache))
    if missing:
        print(f"members not dated, left out: {', '.join(missing)}", file=sys.stderr)
    if shared(now_qs):
        print(f"answered by more than one member: {', '.join(shared(now_qs))}", file=sys.stderr)
    base = json.loads((Path(__file__).resolve().parent / "uesp.en.json").read_text())["queries"]
    past_qs = past(base, decisions)
    print(f"{len(now_qs)} now: questions, {len(past_qs)} past:", file=sys.stderr)
    generate.write(f"{NAME}.en", "../../.cache/corpora/uesp/manifest.time.en-US.json",
                   now_qs + past_qs)


KEYS = ("y agree   1/2 take a judge's   e edit   x timeless   s skip   u undo   q quit",
        "j/k scroll   space/b page")


def session(scr, keys, docs, decisions, replies):
    ui = review.Screen(scr)
    history, i = [], 0
    while 0 <= i < len(keys):
        key = keys[i]
        d, record = docs[key], decisions.get(key, {})
        text, js = d["text"], record.get("judged", {})
        props = [js.get(m, NOT_ASKED) for m in review.JUDGES]
        both = agreed(record)
        shown = [y for p in props if isinstance(p, dict)
                 for v in [p["valid"], *(q["valid"] for q in p["periods"])]
                 for y in v.values() if y is not None]
        marks = {w.lower() for y in shown for w in eras.format(y).split()}
        body = review.wrap(text, scr.getmaxyx()[1] - 2)
        first = next((n for n, para in enumerate(text.split("\n\n"))
                      if any(eras.written(y, para) for y in shown)), 0)
        scroll, note = max(0, body[1][first] - 1), None
        while True:
            header = [(f"page {i + 1}/{len(keys)}  {key}  [{NAME}]", ui.c.A_DIM),
                      (d["title"], ui.c.A_BOLD),
                      ("judges agree" if both is not None else "judges differ", ui.c.A_BOLD)]
            for n, (m, p) in enumerate(zip(review.JUDGES, props), 1):
                said = NOT_ASKED if p == NOT_ASKED else show(p)
                header.append((f"{n}. {m}: {said}", 0))
                r = replies.get(key, {}).get(m) or {}
                for end in ("from", "to"):
                    if r.get(f"{end}_quote"):
                        header.append((f"   {end} {r.get(end)}: “{r[f'{end}_quote']}”", ui.c.A_DIM))
            if note:
                header.append((note, ui.c.A_DIM))
            limit = ui.draw(header, body, KEYS, marks, scroll)
            h = scr.getmaxyx()[0]
            k = scr.get_wch()
            room = max(1, h - len(header) - 4)
            choice = None
            if k in ("j", ui.c.KEY_DOWN):
                scroll = min(limit, scroll + 1)
            elif k in ("k", ui.c.KEY_UP):
                scroll = max(0, scroll - 1)
            elif k in (" ", ui.c.KEY_NPAGE):
                scroll = min(limit, scroll + room)
            elif k in ("b", ui.c.KEY_PPAGE):
                scroll = max(0, scroll - room)
            elif k == "q":
                return
            elif k == "s":
                i += 1
                break
            elif k == "u" and history:
                i, back, before = history.pop()
                review.save_record(NAME, back, before)
                decisions[back] = before
                break
            elif k == "y" and both is not None:
                choice = both
            elif k in ("1", "2") and isinstance(props[int(k) - 1], dict):
                choice = props[int(k) - 1]
            elif k == "x":
                choice = {"valid": {"from": None, "to": None}, "periods": []}
            elif k == "e":
                start = next((show(p) for p in props if isinstance(p, dict)), f"{OPEN} - {OPEN}")
                typed = ui.ask("interval: ", start)
                if typed:
                    got = read(typed, headings(text))
                    if isinstance(got, str):
                        note = got
                    else:
                        choice = got
            if choice is not None:
                before = review.load(NAME).get(key)
                record = {**(before or {}), "decided": choice}
                history.append((i, key, before))
                review.save_record(NAME, key, record)
                decisions[key] = record
                i += 1
                break


TIMELESS = "timeless"


def apply(entries, decisions, keys, docs, by):
    """The records a list of `{key, interval}` decisions makes, `interval`
    in `show`'s form or `timeless`, each marked as decided `by` its
    decider; and what is wrong with the rest. A page already decided
    keeps its decision: a person's is never overwritten by a batch."""
    made, problems = {}, []
    for e in entries:
        key, line = e.get("key"), (e.get("interval") or "").strip()
        if key not in keys:
            problems.append(f"{key}: not a dated page")
        elif decided(decisions.get(key)) is not None:
            problems.append(f"{key}: already decided, kept")
        else:
            got = ({"valid": {"from": None, "to": None}, "periods": []} if line == TIMELESS
                   else read(line, headings(docs[key]["text"])))
            if isinstance(got, str):
                problems.append(f"{key}: {got}")
            else:
                made[key] = {**decisions.get(key, {}), "decided": got, "by": by}
    return made, problems


def describe(key, docs, decisions, replies):
    """A page as a reviewer who is not at the terminal needs it: where its
    text is, its sections, and each judge's proposal with its quotes."""
    d, js = docs[key], decisions.get(key, {}).get("judged", {})
    lines = [f"{key}: {d['title']}", f"text: {SOURCE.parent / d['path']}",
             "sections: " + ("; ".join(headings(d["text"])) or "none")]
    for m in review.JUDGES:
        p = js.get(m, NOT_ASKED)
        lines.append(f"{m}: {NOT_ASKED if p == NOT_ASKED else show(p)}")
        r = replies.get(key, {}).get(m) or {}
        lines += [f"  {end} {r.get(end)}: {r[end + '_quote']}"
                  for end in ("from", "to") if r.get(f"{end}_quote")]
    if decided(decisions.get(key)) is not None:
        lines.append(f"decided by {decisions[key].get('by', 'a person')}: "
                     f"{show(decided(decisions[key]))}")
    return lines


def main(argv):
    usage = __doc__.split("\n\n")[1]
    if not argv or argv[0] not in ("annotate", "review", "stats", "manifest", "suite", "show",
                                   "check", "decide"):
        sys.exit(usage)
    if argv[0] == "suite":
        write_suite()
        return
    if argv[0] == "manifest":
        write_manifest("--valid" in argv)
        return
    if argv[0] == "annotate":
        models = [argv[i + 1] for i, a in enumerate(argv) if a == "--model"] or list(review.JUDGES)
        annotate(models)
        return
    docs = pages()
    keys = [k for k, d in docs.items() if dates(d["text"])]
    decisions = review.load(NAME)
    if argv[0] == "stats":
        print("\n".join(stats(decisions, keys)))
        return
    replies = generate.Cache(f"{NAME}.replies", review.JUDGE_CACHE).data
    if argv[0] == "show":
        print("\n".join(line for k in (argv[1:] or queue(decisions, keys))
                        for line in [*describe(k, docs, decisions, replies), ""]))
        return
    if argv[0] in ("check", "decide"):
        if argv[0] == "check":
            entries, by = [{"key": argv[1], "interval": argv[2]}], None
        else:
            lines = Path(argv[1]).read_text(encoding="utf-8").splitlines()
            entries = [json.loads(line) for line in lines if line.strip()]
            by = argv[argv.index("--by") + 1]
        made, problems = apply(entries, decisions, keys, docs, by)
        print("\n".join(problems), file=sys.stderr)
        if argv[0] == "check":
            print("\n".join(show(r["decided"]) for r in made.values()))
        else:
            decisions = review.load(NAME)
            decisions.update(made)
            review.save(NAME, decisions)
            print(f"{len(made)} decided by {by}, {len(problems)} not")
        sys.exit(1 if problems else 0)
    import curses
    curses.wrapper(session, queue(decisions, keys), docs, decisions, replies)
    print("\n".join(stats(review.load(NAME), keys)))


if __name__ == "__main__":
    main(sys.argv[1:])
