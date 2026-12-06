"""The review's rules: what is shown, in what order, and what a decision
does to a suite."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402
import judge  # noqa: E402
import review  # noqa: E402


def q(qid, text="Where does the Jarl of Whiterun hold court?", relevant=None, **extra):
    return {"id": qid, "text": text, "relevant": relevant if relevant is not None else {qid: 2},
            **extra}


class Pool(unittest.TestCase):
    def test_worst_ranked_first_and_only_documents_above_the_answer(self):
        queries = [q("a"), q("b"), q("c"), q("d"), q("hop:a+b", relevant={"a": 2, "b": 2})]
        run = {"a": ["x", "y", "a", "w"], # rank 3
               "b": ["b", "x"],           # rank 1: nothing to judge
               "c": ["x", "y"],           # missed
               "d": ["x", "d"],           # rank 2
               "hop:a+b": ["z", "b", "a"]}
        got = [(r, item["id"], c) for r, item, c, _ in review.pool(queries, run, {})]
        self.assertEqual(got, [(None, "c", ["x", "y"]), (3, "a", ["x", "y"]),
                               (2, "d", ["x"]), (2, "hop:a+b", ["z"])])

    def test_scoped_copies_unanswerable_and_pooled_questions_are_left_out(self):
        queries = [q("a"), q("scholar:a", accessible=["a"]), q("e", relevant={})]
        run = {"a": ["x", "a"], "scholar:a": ["a"], "e": ["x"]}
        self.assertEqual([i["id"] for _, i, _, _ in review.pool(queries, run, {})], ["a"])
        done = {"a": {"sha": review.sha(queries[0]["text"]), "grades": {"x": 0}}}
        self.assertEqual(review.pool(queries, run, done), [])

    def test_a_decision_on_other_text_does_not_count_as_done(self):
        queries = [q("a")]
        stale = {"a": {"sha": review.sha("an older question"), "grades": {"x": 0}}}
        self.assertEqual(len(review.pool(queries, {"a": ["x", "a"]}, stale)), 1)


class Apply(unittest.TestCase):
    def test_reject_edit_and_grades(self):
        a, b, c = q("a", "Who rules Whiterun?"), q("b", "Who built Dragonsreach?"), q("c")
        decisions = {
            "a": {"sha": review.sha(a["text"]), "verdict": "reject"},
            "b": {"sha": review.sha(b["text"]), "verdict": "edit", "text": "Who built the keep?"},
            "c": {"sha": review.sha(c["text"]), "grades": {"x": 2, "y": 1, "z": 0, "c": 1}},
        }
        out, edited, applied, stale = review.apply([a, b, c], decisions)
        self.assertEqual([i["id"] for i in out], ["b", "c"])
        self.assertEqual(out[0]["text"], "Who built the keep?")
        self.assertEqual(out[1]["relevant"], {"c": 2, "x": 2, "y": 1})
        self.assertEqual((edited, applied, stale), ({"b"}, 3, []))

    def test_a_decision_on_other_text_is_stale_and_changes_nothing(self):
        a = q("a")
        decisions = {"a": {"sha": review.sha("an older question"), "verdict": "reject"},
                     "gone": {"sha": "0", "verdict": "reject"}}
        out, _, applied, stale = review.apply([a], decisions)
        self.assertEqual(out, [a])
        self.assertEqual((applied, stale), (0, ["a", "gone"]))

    def test_an_applied_rewrite_still_matches_its_decision(self):
        record = {"sha": review.sha("old"), "verdict": "edit", "text": "new"}
        self.assertTrue(review.matches(record, "new"))
        self.assertFalse(review.matches(record, "other"))


class Sample(unittest.TestCase):
    def test_stable_and_in_proportion(self):
        queries = [q(f"p{i}") for i in range(90)] + [q(f"hop:p{i}+p{i + 1}") for i in range(30)]
        queries += [q("scholar:p1", accessible=["p1"])]
        first = review.sample(queries, 40)
        self.assertEqual(first, review.sample(list(reversed(queries)), 40))
        self.assertEqual(sum(i["id"].startswith("hop:") for i in first), 10)
        self.assertNotIn("scholar:p1", [i["id"] for i in first])
        self.assertNotEqual(first, review.sample(queries, 40, seed=1))


class Numbers(unittest.TestCase):
    def test_wilson(self):
        low, high = review.wilson(10, 100)
        self.assertAlmostEqual(low, 0.0552, places=4)
        self.assertAlmostEqual(high, 0.1744, places=4)
        self.assertEqual(review.wilson(0, 0), (0.0, 1.0))
        self.assertEqual(review.wilson(0, 50)[0], 0.0)

    def test_anchor_is_the_paragraph_sharing_most_words(self):
        paragraphs = ["# Whiterun", "A city of the plains.", "Jarl Balgruuf holds court in "
                      "Dragonsreach.", "Dragonsreach was built to hold a dragon."]
        self.assertEqual(review.anchor(paragraphs, "Where does Jarl Balgruuf hold court?"), 2)
        self.assertEqual(review.anchor(paragraphs, "Who built Dragonsreach?"), 3)
        self.assertEqual(review.anchor(paragraphs, "Tell me of Dragonsreach."), 2)


class Stats(unittest.TestCase):
    def test_noise_is_the_sample_only_and_stale_decisions_are_named(self):
        a, b, c = q("a", "Who rules Whiterun?"), q("b", "Who built Dragonsreach?"), q("c")
        decisions = {
            "a": {"sha": review.sha(a["text"]), "qa": True, "verdict": "keep"},
            "b": {"sha": review.sha(b["text"]), "qa": True, "verdict": "reject"},
            "c": {"sha": review.sha(c["text"]), "verdict": "reject", "grades": {}},
            "d": {"sha": review.sha("gone"), "qa": True, "verdict": "keep"},
            # Rejected, so rightly absent from a reviewed suite.
            "e": {"sha": review.sha("dropped"), "verdict": "reject", "grades": {}},
        }
        lines = review.stats("t", [a, b, c], decisions)
        self.assertIn("QA: 3 read, 1 rejected", lines[1])
        self.assertTrue(lines[-1].startswith("Stale") and lines[-1].endswith(": d"))


def judged(text, **grades_by_judge):
    """A record two judges graded: judge name -> {doc: grade}."""
    return {"sha": review.sha(text),
            "judged": {m: {"grades": g} for m, g in grades_by_judge.items()}}


A_JUDGE, B_JUDGE = review.JUDGES


def ids_where(audited, n=400):
    return [f"q{i}" for i in range(n) if review.audited(f"q{i}") == audited]


class Judges(unittest.TestCase):
    def test_consensus_needs_every_judge_and_a_valid_grade(self):
        r = judged("t", **{A_JUDGE: {"x": 2, "y": 1, "z": None, "w": 0},
                           B_JUDGE: {"x": 2, "y": 2, "z": None}})
        self.assertEqual([review.consensus(r, d) for d in "xyzw"], [2, None, None, None])
        self.assertEqual(review.consensus(judged("t", **{A_JUDGE: {"x": 0}, B_JUDGE: {"x": 0}}),
                                          "x"), 0)

    def test_disputed_documents_only_unless_audited_then_all_blind(self):
        free, audit = ids_where(False)[0], ids_where(True)[0]
        grades = {A_JUDGE: {"x": 2, "y": 0}, B_JUDGE: {"x": 2, "y": 1}}
        queries = [q(free), q(audit)]
        run = {free: ["x", "y", free], audit: ["x", "y", audit]}
        decisions = {free: judged(queries[0]["text"], **grades),
                     audit: judged(queries[1]["text"], **grades)}
        got = {item["id"]: (c, b) for _, item, c, b in review.pool(queries, run, decisions)}
        self.assertEqual(got, {free: (["y"], False), audit: (["x", "y"], True)})
        # Before any judge, nothing is blind: there is nothing to hide.
        got = {item["id"]: b for _, item, _, b in review.pool(queries, run, {})}
        self.assertEqual(got, {free: False, audit: False})

    def test_the_gate_opens_on_enough_agreeing_audit_documents(self):
        audit = ids_where(True)[:4]
        grades = {A_JUDGE: {"x": 2, "y": 0}, B_JUDGE: {"x": 2, "y": 0}}
        decisions = {i: judged("t", **grades) for i in audit}
        self.assertFalse(review.gate(decisions, 4)[0])  # nobody has graded the audit
        decisions[audit[0]]["grades"] = {"x": 2, "y": 0}
        is_open, why = review.gate(decisions, 4)  # agreeing so far, but too few
        self.assertFalse(is_open)
        self.assertIn("2 of the 4", why)
        decisions[audit[1]]["grades"] = {"x": 2, "y": 0}
        is_open, why = review.gate(decisions, 4)  # half the audit is enough
        self.assertTrue(is_open)
        self.assertIn("on 4 audit documents a person graded, of 8", why)
        for i in audit:
            decisions[i]["grades"] = {"x": 2, "y": 0}
        decisions[audit[0]]["grades"] = {"x": 0, "y": 2}  # the person disagrees once
        is_open, why = review.gate(decisions, 4)  # kappa 0.5: above chance, below the bar
        self.assertFalse(is_open)
        self.assertIn("kappa 0.50", why)
        is_open, why = review.gate({ids_where(False)[0]: judged("t", **grades)})
        self.assertFalse(is_open)
        self.assertIn("no judged question", why)

    def test_a_settled_grade_stands_where_the_judges_dispute(self):
        r = judged("t", **{A_JUDGE: {"x": 2, "y": 0}, B_JUDGE: {"x": 2, "y": 1}})
        r["settled"] = {"by": "m", "grades": {"x": 0, "y": 1}}
        self.assertEqual([review.machine(r, d) for d in "xyz"], [2, 1, None])
        audit = ids_where(True)[0]
        r["grades"] = {"x": 2, "y": 0}
        self.assertEqual(sorted(review.audit_pairs({audit: r})), [(0, 1), (2, 2)])
        # Settled, a document leaves the person's queue.
        free = ids_where(False)[0]
        rec = judged(q(free)["text"], **{A_JUDGE: {"y": 0}, B_JUDGE: {"y": 1}})
        run = {free: ["y", free]}
        self.assertEqual(len(review.pool([q(free)], run, {free: rec})), 1)
        rec["settled"] = {"by": "m", "grades": {"y": 1}}
        self.assertEqual(review.pool([q(free)], run, {free: rec}), [])
        self.assertEqual(review.apply([q(free)], {free: rec}, judges=True)[0][0]["relevant"],
                         {free: 2, "y": 1})
        lines = "\n".join(review.stats("t", [], {free: rec}))
        self.assertIn("Pool disputes settled by m: 1 documents, 0 graded 2, 1 graded 1, 0 graded 0",
                      lines)

    def test_judges_apply_only_through_the_gate_and_a_person_overrides_them(self):
        a = q("a")
        r = judged(a["text"], **{A_JUDGE: {"x": 2, "y": 1, "z": 1},
                                 B_JUDGE: {"x": 2, "y": 1, "z": 2}})
        r["grades"] = {"y": 0}
        self.assertEqual(review.apply([a], {"a": r})[0][0]["relevant"], {"a": 2})
        self.assertEqual(review.apply([a], {"a": r}, judges=True)[0][0]["relevant"],
                         {"a": 2, "x": 2})

    def test_weighted_kappa(self):
        # By hand: both sides grade (3, 1, 4) of 8 as (0, 1, 2); observed
        # weighted agreement 7/8, by chance 33/64, kappa 23/31.
        pairs = [(0, 0), (2, 2), (1, 2), (2, 1)] + [(0, 0), (2, 2), (0, 0), (2, 2)]
        self.assertAlmostEqual(review.weighted_kappa(pairs), 23 / 31)
        self.assertEqual(review.weighted_kappa([(1, 1)] * 5), 1.0)
        self.assertEqual(review.weighted_kappa([]), 0.0)

    def test_qa_queue_is_the_sample_blind_then_the_flagged(self):
        queries = [q(f"p{i}") for i in range(30)]
        in_sample = {i["id"] for i in review.sample(queries, 5)}
        outside = sorted({i["id"] for i in queries} - in_sample)
        flag = {"sha": review.sha(queries[0]["text"]),
                "judged": {A_JUDGE: {"answerable": True}, B_JUDGE: {"answerable": None}}}
        fine = {"sha": flag["sha"],
                "judged": {A_JUDGE: {"answerable": True}, B_JUDGE: {"answerable": True}}}
        done = sorted(in_sample)[0]
        decisions = {outside[0]: flag, outside[1]: fine,
                     done: {"sha": flag["sha"], "qa": True, "verdict": "keep"}}
        got = [(i["id"], blind) for i, blind in review.qa_queue(queries, decisions, 5)]
        self.assertEqual(got, [(i, True) for i in sorted(in_sample - {done})] + [(outside[0], False)])

    def test_examples_never_come_from_the_audit(self):
        free, audit = ids_where(False)[0], ids_where(True)[0]
        decisions = {free: {"grades": {"x": 2}}, audit: {"grades": {"y": 1}},
                     "p1": {"qa": True, "verdict": "keep"}, "p2": {"qa": True, "verdict": "reject"}}
        self.assertEqual(review.examples(decisions, {"p1"}, "pool"), [(free, "x", 2)])
        self.assertEqual([i for i, _ in review.examples(decisions, {"p1"}, "qa")], ["p2"])

    def test_a_judge_never_writes_over_a_decision_on_other_text(self):
        decisions = {"a": {"sha": review.sha("old"), "qa": True, "verdict": "keep"}}
        self.assertFalse(review.merge_judged(decisions, "a", "new", A_JUDGE, {"answerable": True}))
        self.assertNotIn("judged", decisions["a"])
        self.assertTrue(review.merge_judged(decisions, "a", "old", A_JUDGE, {"grades": {"x": 1}}))
        self.assertTrue(review.merge_judged(decisions, "a", "old", A_JUDGE, {"grades": {"y": 0}}))
        self.assertEqual(decisions["a"]["judged"][A_JUDGE]["grades"], {"x": 1, "y": 0})
        # A QA outcome replaces the last QA outcome, grades kept.
        decisions["a"]["judged"][A_JUDGE]["needs_both"] = False
        self.assertTrue(review.merge_judged(decisions, "a", "old", A_JUDGE, {"answerable": True}))
        self.assertEqual(decisions["a"]["judged"][A_JUDGE],
                         {"grades": {"x": 1, "y": 0}, "answerable": True})


def hop(said_a, said_b, **extra):
    """A multi-hop record: what each judge said answers it."""
    return {"sha": review.sha(HOP["text"]), **extra,
            "judged": {A_JUDGE: {"answerable": True, "answers": said_a},
                       B_JUDGE: {"answerable": True, "answers": said_b}}}


HOP = q("hop:a+b", relevant={"a": 2, "b": 2})


class OnePage(unittest.TestCase):
    def test_one_page_needs_every_judge_naming_it_and_a_person_overrides(self):
        self.assertEqual(review.one_page(hop("a", "a")), "a")
        for differ in (hop("a", "b"), hop("a", "both"), hop("both", "both"), hop("a", None)):
            self.assertIsNone(review.one_page(differ))
        unsure = hop("a", "a")
        unsure["judged"][B_JUDGE]["answerable"] = None
        self.assertIsNone(review.one_page(unsure))
        self.assertEqual(review.one_page(hop("both", "both", answers="b")), "b")
        self.assertIsNone(review.one_page(hop("a", "a", answers="both")))

    def test_flagged_when_judges_differ_on_the_page_not_when_they_agree(self):
        self.assertFalse(review.flagged(hop("a", "a")))
        self.assertFalse(review.flagged(hop("both", "both")))
        self.assertTrue(review.flagged(hop("a", "b")))
        self.assertTrue(review.flagged(hop("a", "both")))
        self.assertTrue(review.flagged(hop("a", None)))
        self.assertTrue(review.flagged(hop(None, None)))
        self.assertTrue(review.flagged({"judged": {A_JUDGE: {"answerable": False},
                                                   B_JUDGE: {"answerable": True}}}))
        self.assertFalse(review.flagged({"judged": {A_JUDGE: {"grades": {"x": 2}}}}))

    def test_a_page_that_answers_alone_keeps_2_and_the_other_drops_to_1(self):
        relevant = lambda r: review.apply([HOP], {HOP["id"]: r})[0][0]["relevant"]
        self.assertEqual(relevant(hop("b", "b")), {"a": 1, "b": 2})
        pooled = hop("b", "b", grades={"x": 2})
        self.assertEqual(relevant(pooled), {"a": 1, "b": 2, "x": 2})
        self.assertEqual(relevant(hop("b", "b", answers="both")), {"a": 2, "b": 2})
        self.assertEqual(relevant(hop("both", "both", answers="a")), {"a": 2, "b": 1})
        # Rewritten, the judges' reading is of other text: only a person's stands.
        edit = hop("b", "b", verdict="edit", text="Which page now?")
        self.assertEqual(relevant(edit), {"a": 2, "b": 2})
        self.assertEqual(relevant({**edit, "answers": "a"}), {"a": 2, "b": 1})
        # A single-page question is never relabelled, whatever a record says.
        single = q("c+d", relevant={"c": 2, "d": 2})
        r = {"sha": review.sha(single["text"]), "answers": "d"}
        self.assertEqual(review.apply([single], {"c+d": r})[0][0]["relevant"], {"c": 2, "d": 2})


class Settle(unittest.TestCase):
    PAGES = {"a": {"text": "He ruled the hold for forty years."},
             "b": {"text": "His sister ruled after him."}}

    def ruling(self, **kw):
        return judge.settled({"id": HOP["id"], **kw}, HOP, self.PAGES, "m")

    def test_a_ruling_holds_only_on_quotes_from_its_pages(self):
        self.assertEqual(self.ruling(verdict="keep", answers="a",
                                     quotes={"a": "ruled the hold for forty years"}, note="n"),
                         {"verdict": "keep", "qa": True, "answers": "a", "note": "n", "by": "m"})
        self.assertIsNone(self.ruling(verdict="keep", answers="a",
                                      quotes={"a": "His sister ruled after him"}))
        both = {"a": "ruled the hold for forty years", "b": "His sister ruled after him"}
        self.assertEqual(self.ruling(verdict="keep", answers="both", quotes=both)["answers"], "both")
        self.assertIsNone(self.ruling(verdict="keep", answers="both", quotes={"a": both["a"]}))
        self.assertIsNone(self.ruling(verdict="keep", answers="c", quotes={"c": both["a"]}))
        self.assertIsNone(self.ruling(verdict="maybe", answers="a", quotes=both))
        self.assertEqual(self.ruling(verdict="reject", note="hinted")["verdict"], "reject")

    def test_a_settled_pool_grade_holds_only_on_a_quote_from_its_page(self):
        grade = lambda **kw: judge.settled_grade({"id": "q", **kw}, self.PAGES)
        self.assertEqual(grade(doc="a", grade=2, quote="ruled the hold for forty years"), 2)
        self.assertIsNone(grade(doc="a", grade=1, quote="His sister ruled after him"))
        self.assertEqual(grade(doc="b", grade=0, quote=""), 0)
        self.assertIsNone(grade(doc="c", grade=0, quote=""))
        self.assertIsNone(grade(doc="a", grade=3, quote="ruled the hold for forty years"))

    def test_a_models_ruling_is_counted_apart_from_a_persons(self):
        decisions = {"p1": {"qa": True, "verdict": "reject"},
                     "hop:a+b": {"qa": True, "verdict": "reject", "by": "m"},
                     "hop:c+d": {"qa": True, "verdict": "keep", "answers": "both", "by": "m"},
                     "hop:e+f": {"qa": True, "verdict": "keep", "answers": "e", "by": "m"}}
        for qid, r in decisions.items():
            r["judged"] = {A_JUDGE: {"answerable": False, "answers": None},
                           B_JUDGE: {"answerable": True, "answers": "both"}}
        lines = review.stats("t", [], decisions)
        self.assertIn("QA: 1 read, 1 rejected", lines[1])
        self.assertIn("of 1 the person rejected, 1 were flagged", "\n".join(lines))
        self.assertIn("the person agreed on 0 of 0", "\n".join(lines))
        self.assertIn("Settled by m, not a person: 3; 1 rejected, 1 need both pages, 1 one page",
                      "\n".join(lines))


class Quotes(unittest.TestCase):
    def test_a_quote_must_be_in_the_text(self):
        text = "The Jarl of **Riften** was assassinated.\nHe ruled the hold  for forty years."
        self.assertTrue(judge.verify_quote("he ruled the hold for forty years", text))
        self.assertTrue(judge.verify_quote("The Jarl of Riften was assassinated", text))
        self.assertTrue(judge.verify_quote("The Jarl of Riften... forty years", text))
        self.assertFalse(judge.verify_quote("He ruled the hold for fifty years", text))
        self.assertFalse(judge.verify_quote("", text))
        self.assertFalse(judge.verify_quote("forty", text))

    def test_a_grade_or_answer_without_a_real_quote_is_null(self):
        passage = "He ruled the hold for forty years."
        self.assertEqual(judge.pool_outcome({"quote": "ruled the hold for forty years",
                                             "grade": 2}, passage), 2)
        self.assertIsNone(judge.pool_outcome({"quote": "ruled for fifty years", "grade": 2},
                                             passage))
        self.assertEqual(judge.pool_outcome({"quote": "", "grade": 0}, passage), 0)
        self.assertIsNone(judge.pool_outcome({"quote": "ruled for fifty years", "grade": 1},
                                             passage))
        self.assertIsNone(judge.pool_outcome(None, passage))
        # A 1 must say which part of the answer it supplies.
        said = {"quote": "ruled the hold for forty years", "grade": 1}
        self.assertIsNone(judge.pool_outcome({**said, "supplies": " "}, passage))
        self.assertEqual(judge.pool_outcome({**said, "supplies": "how long"}, passage), 1)
        self.assertEqual(judge.qa_outcome({"quote": "nothing like it", "answerable": False},
                                          passage), {"answerable": False})
        self.assertEqual(judge.qa_outcome({"quote": "nothing like it", "answerable": True},
                                          passage), {"answerable": None})

    def test_a_hop_names_the_page_that_answers_only_if_the_quote_is_there(self):
        pages = [("a", "He ruled the hold for forty years."), ("b", "His sister ruled after him.")]
        page = " ".join(t for _, t in pages)
        said = lambda which, quote: judge.qa_outcome(
            {"quote": quote, "answerable": True, "pages": which}, page, pages)
        self.assertEqual(said("FIRST", "ruled the hold for forty years"),
                         {"answerable": True, "answers": "a"})
        self.assertEqual(said("SECOND", "His sister ruled after him"),
                         {"answerable": True, "answers": "b"})
        self.assertEqual(said("SECOND", "ruled the hold for forty years")["answers"], None)
        self.assertEqual(said("BOTH", "ruled the hold for forty years")["answers"], "both")
        self.assertEqual(said("NEITHER", "ruled the hold for forty years")["answers"], None)
        self.assertEqual(judge.qa_outcome(None, page, pages), {"answerable": None, "answers": None})

    def test_the_pool_passage_adds_the_closest_paragraphs_the_chunk_lacks(self):
        page = "Maven Black-Briar runs the Thieves Guild.\n\nRiften has a lake.\n\n" \
               "The Thieves Guild of Riften meets in the Ratway."
        got = judge.pool_passage("Riften has a lake.", page,
                                 "Where does the Thieves Guild of Riften meet?")
        self.assertTrue(got.startswith("Riften has a lake."))
        self.assertIn("meets in the Ratway", got)
        self.assertEqual(got.count("Riften has a lake."), 1)
        self.assertLess(got.index("Black-Briar"), got.index("Ratway"))  # in page order


class Ids(unittest.TestCase):
    def test_base_ids(self):
        self.assertEqual(review.base_id("scholar-cannot:whiterun"), "whiterun")
        self.assertEqual(review.base_id("hop:a+b"), "hop:a+b")
        self.assertEqual(review.base_id("whiterun"), "whiterun")


class Hops(unittest.TestCase):
    FIRST = "Jorunn the Skald-King led the Nords against the Akaviri invaders."
    SECOND = "The Akaviri landed at Dir-Kamal in 1E 2703 and were driven back."

    def reply(self, **change):
        return {"first": "Jorunn the Skald-King led the Nords",
                "second": "The Akaviri landed at Dir-Kamal",
                "question": "Where did the invaders Jorunn led the Nords against land?",
                **change}

    def test_a_multi_hop_question_stands_only_on_a_fact_quoted_from_each_page(self):
        ok = generate.hop_question(self.reply(), self.FIRST, self.SECOND)
        self.assertEqual(ok, "Where did the invaders Jorunn led the Nords against land?")
        for bad in ({"first": "Jorunn the Skald-King won at Red Mountain"},
                    {"second": "The Akaviri landed at Solitude"},
                    {"second": "Jorunn the Skald-King led the Nords"},  # the wrong page
                    {"question": "What does the article say Jorunn led against the Akaviri?"},
                    {"question": "Did Jorunn lead the Nords against the Akaviri invaders?"},
                    {"question": ""}):
            self.assertIsNone(generate.hop_question(self.reply(**bad), self.FIRST, self.SECOND),
                              bad)
        self.assertIsNone(generate.hop_question(None, self.FIRST, self.SECOND))


if __name__ == "__main__":
    unittest.main()
