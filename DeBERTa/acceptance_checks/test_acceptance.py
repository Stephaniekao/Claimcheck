"""Synthetic AC3 and original-answer traceability checks."""
from __future__ import annotations
import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "ClaimSplitter"))
from claimcheck_splitter.split import split
from check_quote_exactness import audit


def record(*quotes):
    return {"claims": [{"n": 1, "evidence": list(quotes)}]}


class QuotationAudit(unittest.TestCase):
    def test_exact_unicode_quote_and_offsets(self):
        source = "Header\r\n  Atlas Corp.’s revenue was $20,000 million.\r\nFooter"
        quote = "Atlas Corp.’s revenue was $20,000 million."
        result = audit(record(quote), source)
        self.assertEqual(result["status"], "PASS")
        q = result["quotes"][0]
        self.assertEqual(source[q["start"]:q["end"]], quote)

    def test_fabricated_quote_is_rejected(self):
        self.assertEqual(audit(record("Revenue was $21 billion."), "Revenue was $20 billion.")["status"], "FAIL")

    def test_equivalent_number_is_not_a_verbatim_quote(self):
        self.assertEqual(audit(record("Revenue was $20 billion."), "Revenue was $20,000 million.")["status"], "FAIL")

    def test_missing_and_blank_quotes_do_not_pass(self):
        self.assertEqual(audit(record(), "Some source")["status"], "NOT_VERIFIED_NO_QUOTES")
        self.assertEqual(audit(record(""), "Some source")["status"], "FAIL")

    def test_whitespace_and_case_are_not_silently_normalized(self):
        self.assertEqual(audit(record("Revenue was $20 billion."), "revenue  was $20 billion.")["status"], "FAIL")

    def test_one_invalid_quote_fails_the_record(self):
        self.assertEqual(audit(record("First.", "Made up."), "First. Second.")["status"], "FAIL")

    def test_wrong_export_schema_is_rejected(self):
        with self.assertRaises(ValueError):
            audit({"claims": [{"evidence": [0]}]}, "Source")
        with self.assertRaises(ValueError):
            audit({}, "Source")


class SplitterTrace(unittest.TestCase):
    def check_spans(self, answer):
        claims = split(answer)
        last = 0
        for i, claim in enumerate(claims):
            self.assertEqual(claim.index, i)
            self.assertGreaterEqual(claim.start, last)
            self.assertGreater(claim.end, claim.start)
            self.assertLessEqual(claim.end, len(answer))
            self.assertEqual(answer[claim.start:claim.end], claim.text)
            last = claim.end
        return claims

    def test_offsets_and_financial_sentence_boundaries(self):
        answer = "Atlas Corp. reported $12,000.50 million in 2024. Revenue grew 12.5%. It was $2.5 billion."
        claims = self.check_spans(answer)
        self.assertEqual(len(claims), 3)
        covered = {i for c in claims for i in range(c.start, c.end)}
        self.assertTrue(all(i in covered for i, ch in enumerate(answer) if ch.isalnum()))

    def test_list_markers_and_windows_newlines(self):
        answer = "1. Revenue was $20 billion.\r\n2. Margin was 12.5%."
        claims = self.check_spans(answer)
        self.assertEqual([c.text for c in claims], ["Revenue was $20 billion.", "Margin was 12.5%."])

    def test_unicode_and_indented_source_are_preserved(self):
        answer = "  Atlas Corp.’s margin was 12.5%.\n  Costs were −$2 million."
        claims = self.check_spans(answer)
        self.assertEqual(len(claims), 2)
        self.assertIn("−$2", claims[1].text)

    def test_empty_answer_has_no_invented_claims(self):
        self.assertEqual(split("  \r\n\t"), [])


if __name__ == "__main__":
    unittest.main()
