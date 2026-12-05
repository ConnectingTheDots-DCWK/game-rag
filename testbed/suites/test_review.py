"""The review's rules: what is shown, in what order, and what a decision
does to a suite."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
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
        got = [(r, item["id"], c) for r, item, c in review.pool(queries, run, {})]
        self.assertEqual(got, [(None, "c", ["x", "y"]), (3, "a", ["x", "y"]),
                               (2, "d", ["x"]), (2, "hop:a+b", ["z"])])

    def test_scoped_copies_unanswerable_and_pooled_questions_are_left_out(self):
        queries = [q("a"), q("scholar:a", accessible=["a"]), q("e", relevant={})]
        run = {"a": ["x", "a"], "scholar:a": ["a"], "e": ["x"]}
        self.assertEqual([i["id"] for _, i, _ in review.pool(queries, run, {})], ["a"])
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


class Ids(unittest.TestCase):
    def test_base_ids(self):
        self.assertEqual(review.base_id("scholar-cannot:whiterun"), "whiterun")
        self.assertEqual(review.base_id("hop:a+b"), "hop:a+b")
        self.assertEqual(review.base_id("whiterun"), "whiterun")


if __name__ == "__main__":
    unittest.main()
