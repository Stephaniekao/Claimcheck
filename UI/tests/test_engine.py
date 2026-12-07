"""Engine tests: no Streamlit, no GPU, no network.

    python -m unittest discover UI/tests
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from claimcheck_ui import engine as E  # noqa: E402


class InsertedErrorSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = {x.id: x for x in E.inserted_examples()}

    def test_all_400_claims_load(self):
        self.assertEqual(len(self.examples), 400)

    def test_storyboard_b_example_matches_the_slide(self):
        ex = self.examples["SB-CPB-01"]
        res = E.verify_baseline(ex)
        self.assertEqual(len(res.claims), 1)
        c = res.claims[0]
        self.assertEqual(c.label, E.UNSUPPORTED)
        self.assertEqual(c.rule, "same_item_different_amount")
        self.assertTrue(res.lines[c.evidence[0]].startswith("Total revenues"))  # the line that decided it
        self.assertEqual(c.reference, E.UNSUPPORTED)

    def test_what_if_flips_the_storyboard_b_claim(self):
        ex = self.examples["SB-CPB-01"]
        fixed = ex.answer.replace("revenue for", "segment revenue for").replace(
            "represented the company's entire revenue of", "was")
        self.assertEqual(E.what_if_baseline(ex, fixed).label, E.SUPPORTED)
        self.assertEqual(E.verify_baseline(ex).thresholds, [1 / 3, 2 / 3])

    def test_labels_match_the_logged_baseline_predictions(self):
        """The interface must give the same labels as the committed validation run."""
        logged = pd.read_csv(E.PROJECT / "Baseline" / "outputs" / "inserted_predictions_validation.csv")
        for r in logged.itertuples():
            res = E.verify_baseline(self.examples[r.claim_id])
            self.assertEqual(res.claims[0].label, r.pred, r.claim_id)


class PastedText(unittest.TestCase):
    def test_split_and_verify(self):
        ex = E.custom_example(
            "Campbell's total revenue in fiscal 2024 was $5.26 billion. Snacks revenue was $4,378 million.",
            "Meals & Beverages segment revenue for fiscal 2024: $5,258 million.\n"
            "Snacks segment revenue for fiscal 2024: $4,378 million.\n"
            "Total revenues for fiscal 2024: $9,636 million.")
        res = E.verify_baseline(ex)
        self.assertEqual([c.label for c in res.claims], [E.UNSUPPORTED, E.SUPPORTED])
        self.assertEqual(ex.answer[res.claims[1].start:res.claims[1].end], res.claims[1].text)
        self.assertIsNone(res.claims[0].reference)  # pasted text has no gold label
        self.assertEqual(len(res.needs_review()), 1)

    def test_long_paragraph_becomes_sentences(self):
        para = " ".join(["Revenue was $5 million in 2023."] * 12)
        self.assertEqual(len(E.custom_example("x", para).passage), 12)

    def test_no_passage_is_uncertain(self):
        res = E.verify_baseline(E.custom_example("Revenue was $5 million.", ""))
        self.assertEqual(res.claims[0].label, E.UNCERTAIN)


@unittest.skipUnless(E.ragbench_available(), "RAGBench not downloaded")
class RAGBench(unittest.TestCase):
    def test_validation_only_and_references_attach(self):
        exs = E.ragbench_examples("FinQA", limit=20)
        self.assertTrue(all("validation" in x.source for x in exs))
        res = E.verify_baseline(exs[0])
        self.assertTrue(res.claims)
        self.assertTrue(any(c.reference is not None for c in res.claims))


class FakeDeberta:
    """Stands in for claimcheck_deberta.model.Verifier: high score when the claim's
    number is in the passage."""
    def score(self, claims, passages):
        text = " ".join(passages[0]["sentences"])
        s = [0.99 if any(t in text for t in c.split() if t[0].isdigit()) else 0.01 for c in claims.claim]
        return pd.DataFrame({"score": s, "evidence_used": [text] * len(s)}), 1.0

    def explain(self, claim, passage):
        return {"key": "0", "sentence": passage["sentences"][0], "sentence_score": 0.9}


class Deberta(unittest.TestCase):
    def test_uses_seed_1_saved_settings(self):
        self.assertEqual(E.DEBERTA_SEED, "1")
        self.assertEqual(E.deberta_setting("inserted")["temperature"], 0.65)
        self.assertIn("temperature", E.deberta_setting("ragbench"))

    def test_wrapper_calibrates_and_thresholds(self):
        ex = E.custom_example("Revenue was 9,636 million. Profit was 1 billion.", "Total revenues: 9,636 million.")
        res = E.DebertaVerifier(model=FakeDeberta()).verify(ex)
        self.assertEqual([c.label for c in res.claims], [E.SUPPORTED, E.UNSUPPORTED])
        self.assertEqual(res.claims[0].evidence, [0])
        self.assertTrue(0 <= res.claims[1].score < res.claims[0].score <= 1)

    def test_status_explains_why_off(self):
        ok, why = E.deberta_status()
        self.assertIsInstance(why, str)
        if not ok:
            self.assertTrue(why)


class Feedback(unittest.TestCase):
    def test_round_trip_and_no_label_change(self):
        ex = E.custom_example("Revenue was $5 million.", "Revenue: $5 million.")
        res = E.verify_baseline(ex)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fb.jsonl"
            rec = E.feedback_record("s1", ex, res, res.claims[0], "source_only", E.UNSUPPORTED, [0], " too vague ", 12.34)
            E.save_feedback(rec, path)
            log = E.load_feedback(path)
        self.assertEqual(len(log), 1)
        row = log.iloc[0]
        self.assertIsNone(row.label_shown)              # source-only mode never showed the label
        self.assertEqual(row.label, res.claims[0].label)  # feedback is stored, the label is unchanged
        self.assertEqual(row.comment, "too vague")
        self.assertEqual(row.better_evidence, [res.lines[0]])
        self.assertFalse(row.agrees_with_label)

    def test_missing_log_is_empty(self):
        self.assertTrue(E.load_feedback(Path(tempfile.gettempdir()) / "does-not-exist.jsonl").empty)


class StakeholderView(unittest.TestCase):
    def test_campbell_demo_shows_all_three_labels(self):
        demo = E.demo_examples()[0]
        res = E.verify_baseline(demo)
        self.assertEqual([c.label for c in res.claims], [E.UNSUPPORTED, E.SUPPORTED, E.SUPPORTED, E.UNCERTAIN])
        self.assertEqual(demo.reference, {})  # stakeholders never see reference labels
        self.assertEqual(E.summary(res)["headline"], "2 of 4 statements need checking before you rely on this answer.")

    def test_every_rule_has_a_plain_reason(self):
        rules_used = {"amount_and_keywords_match", "same_item_different_amount", "amount_matches_keywords_partial",
                      "amount_matches_other_item", "derived_value", "amount_not_in_passage", "no_amount", "no_passage"}
        self.assertEqual(rules_used, set(E.PLAIN_RULE))
        self.assertEqual(set(E.RULE_TEXT), set(E.PLAIN_RULE))

    def test_summary_wording(self):
        ok = E.verify_baseline(E.custom_example("Revenue was $5 million.", "Revenue: $5 million."))
        self.assertEqual(E.summary(ok)["headline"], "The statement is backed by the cited source.")
        bad = E.verify_baseline(E.custom_example("Revenue was $6 million.", "Revenue: $5 million."))
        self.assertEqual(E.summary(bad)["headline"], "This statement needs checking before you rely on it.")

    def test_record_has_no_user_details_and_lists_evidence(self):
        ex = E.custom_example("Revenue was $6 million.", "Revenue: $5 million.")
        rec = E.verification_record(ex, E.verify_baseline(ex))
        self.assertNotIn("session", rec)
        self.assertEqual(rec["claims"][0]["evidence"], ["Revenue: $5 million."])
        self.assertIn("not verified as true", rec["note"])


class AcceptanceHandoff(unittest.TestCase):
    """Chengyuan's UI handoff (DeBERTa/acceptance_checks/UI_HANDOFF.md)."""

    def test_source_text_is_required_before_checking(self):
        self.assertTrue(E.missing_input("Revenue was $5 million.", "  \n "))
        self.assertTrue(E.missing_input("", "Revenue: $5 million."))
        self.assertEqual(E.missing_input("Revenue was $5 million.", "Revenue: $5 million."), "")

    def test_exported_quotes_pass_the_exactness_audit(self):
        sys.path.insert(0, str(E.PROJECT / "DeBERTa" / "acceptance_checks"))
        from check_quote_exactness import audit
        source = ("  Atlas Corp.\u2019s revenue in 2024 was $20,000 million.  \r\n\n"
                  + " ".join(["Operating income rose to \u20ac1.2 billion in 2024."] * 12) + "\nNet loss was $3 million.")
        ex = E.custom_example("Atlas Corp.\u2019s revenue in 2024 was $20,000 million. Net loss was $4 million.", source)
        for verify in (E.verify_baseline, E.DebertaVerifier(model=FakeDeberta()).verify):
            rec = E.verification_record(ex, verify(ex))
            self.assertEqual(rec["source_text"], source)
            result = audit(rec, rec["source_text"])
            self.assertEqual(result["status"], "PASS", result)


class Chat(unittest.TestCase):
    """The offline answerer on the Ask page: quote the best-matching lines, then check them."""

    def setUp(self):
        self.lines = E.demo_examples()[0].passage

    def test_answers_quote_the_matching_line_and_are_checked(self):
        for q, line in [("What were total revenues in fiscal 2024?", 3), ("How much revenue came from Snacks?", 2),
                        ("What was Meals & Beverages segment revenue?", 1)]:
            ex, res, picked = E.ask(q, self.lines, "Campbell", E.verify_baseline)
            self.assertEqual(picked, [line], q)
            self.assertEqual([c.label for c in res.claims], [E.SUPPORTED], q)
            self.assertEqual(res.claims[0].evidence[0], line, q)  # the citation points at the quoted line

    def test_no_match_gives_no_answer(self):
        ex, res, picked = E.ask("Who is the CEO?", self.lines, "Campbell", E.verify_baseline)
        self.assertEqual(picked, [])
        self.assertIsNone(res)

    def test_table_rows_become_readable_lines(self):
        rows = '[["", "2004", "2003"], ["other intangible assets net", "$ 985303", "$ 1019749"]]'
        self.assertEqual(E.readable_lines(["Intro .", rows]),
                         ["Intro .", "other intangible assets net: 2004 $ 985303; 2003 $ 1019749."])
        self.assertEqual(E.readable_lines(["[[not json"]), ["[[not json"])


@unittest.skipUnless(E.walkthrough_available(), "Data/Walkthrough not pulled")
class Walkthrough(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.answers, cls.plan = E.walkthrough_answers(), E.walkthrough_assignment()

    def test_every_answer_splits_like_the_answer_key(self):
        key = E._walkthrough_key()
        for aid, ex in self.answers.items():
            res = E.verify_baseline(ex)
            self.assertEqual([c.text for c in res.claims], [g["claim"] for g in key[aid]], aid)

    def test_scoring_one_answer(self):
        task = {**self.plan["P01"][0], "participant_id": "P01"}   # W1, source + ClaimCheck
        res = E.verify_baseline(self.answers[task["answer_id"]])
        gold = [g["label"] for g in E._walkthrough_key()[task["answer_id"]]]
        # mark every wrong statement Wrong, and one correct statement Wrong as well
        first_ok = gold.index(E.SUPPORTED)
        judged = ["Wrong" if g != E.SUPPORTED or i == first_ok else "Correct" for i, g in enumerate(gold)]
        row, detail = E.walkthrough_record(task, res, judged, 42.04, " ok ")
        self.assertEqual((row["errors_in_answer"], row["errors_caught"], row["false_flags"]), (2, 2, 1))
        self.assertEqual((row["time_seconds"], row["notes"], row["accepted_wrong_supported"]), (42.0, "ok", 0))
        self.assertEqual(list(row), E.RECORD_FIELDS)
        self.assertEqual(len(detail), len(gold))

    def test_source_only_hides_labels_and_save_writes_template(self):
        task = {**self.plan["P02"][0], "participant_id": "P02"}   # W1, source only
        res = E.verify_baseline(self.answers[task["answer_id"]])
        row, detail = E.walkthrough_record(task, res, ["Not sure"] * len(res.claims), 10)
        self.assertEqual((row["errors_caught"], row["false_flags"], row["accepted_wrong_supported"]), (0, 0, ""))
        self.assertTrue(all(d["claimcheck_label_shown"] is None for d in detail))
        with tempfile.TemporaryDirectory() as d:
            path = E.save_walkthrough("P02", [row], detail, res.verifier, Path(d))
            self.assertEqual(list(pd.read_csv(path).columns), E.RECORD_FIELDS)
            template = pd.read_csv(E.WALKTHROUGH / "walkthrough_record_template.csv")
            self.assertEqual(list(template.columns), E.RECORD_FIELDS)


@unittest.skipUnless(E.ragbench_available(), "RAGBench not downloaded")
class RagbenchIds(unittest.TestCase):
    def test_ids_are_unique(self):
        for subset in E.RAG_SUBSETS:
            xs = E.ragbench_examples(subset)
            self.assertEqual(len(xs), len({x.id for x in xs}), subset)


if __name__ == "__main__":
    unittest.main()
