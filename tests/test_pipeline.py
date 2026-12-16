"""Run with: python -m unittest -v"""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import validate
from rag.generation import FALLBACK
from rag.pipeline import Paths, run
from rag.validation import finalize, validate_answer

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_KB = json.loads((ROOT / "kb_documents.json").read_text())
SAMPLE_Q = json.loads((ROOT / "queries.json").read_text())


def run_pipeline(kb, queries, mode="hybrid"):
    tmp = Path(tempfile.mkdtemp())
    (tmp / "kb.json").write_text(json.dumps(kb))
    (tmp / "q.json").write_text(json.dumps(queries))
    run(Paths(tmp / "kb.json", tmp / "q.json", tmp), "all", mode)
    load = lambda n: json.loads((tmp / n).read_text())
    return tmp, load


class EndToEnd(unittest.TestCase):
    def test_sample_fixture_all_modes(self):
        for mode in ("bm25", "tfidf", "hybrid"):
            tmp, load = run_pipeline(SAMPLE_KB, SAMPLE_Q, mode)
            for r in load("retrieval_results.json"):
                self.assertEqual(len(r["results"]), 3)
            for a in load("answers.json"):
                self.assertTrue(a["used_fallback"] or a["citations"])
                self.assertTrue(set(a["citations"]) <= set(a["retrieved_doc_ids"]))
            self.assertEqual(validate.main(["--dir", str(tmp), "--kb", str(tmp / "kb.json"),
                                            "--queries", str(tmp / "q.json")]), 0)

    def test_off_topic_query_falls_back(self):
        q = [{"query_id": "X1", "question": "Do you sell crypto staking products in Brazil?"},
             {"query_id": "X2", "question": "Can I get a refund on my subscription account?"}]
        _, load = run_pipeline(SAMPLE_KB, q)
        for a in load("answers.json"):
            self.assertTrue(a["used_fallback"], a)
            self.assertEqual(a["answer"], FALLBACK)
            self.assertEqual(a["citations"], [])

    def test_replacement_fixture_and_order_independence(self):
        kb = [
            {"doc_id": "KB-100", "title": "Card delivery", "text": "Debit cards are delivered within 10 business days. Tracking is not available for standard delivery."},
            {"doc_id": "KB-200", "title": "Two-factor authentication", "text": "Two-factor authentication can be reset only after a video identity check. Support cannot disable two-factor authentication over chat."},
            {"doc_id": "KB-300", "title": "Deposit limits", "text": "The daily deposit limit for unverified accounts is 500 EUR. Verified accounts have no daily deposit limit."},
            {"doc_id": "KB-400", "title": "Account closure", "text": "Users can close their account from settings once the balance is zero."},
        ]
        q = [{"query_id": "a", "question": "How long does debit card delivery take?"},
             {"query_id": "b", "question": "Can support turn off two-factor authentication for me in chat?"},
             {"query_id": "c", "question": "What is the deposit limit if I am unverified?"},
             {"query_id": "d", "question": "What is the weather tomorrow?"}]
        _, load1 = run_pipeline(kb, q)
        shuffled = kb[:]
        random.Random(7).shuffle(shuffled)
        _, load2 = run_pipeline(shuffled, q)
        a1, a2 = load1("answers.json"), load2("answers.json")
        self.assertEqual(a1, a2, "output must not depend on document order")
        by = {a["query_id"]: a for a in a1}
        self.assertEqual(by["a"]["citations"], ["KB-100"])
        self.assertEqual(by["b"]["citations"], ["KB-200"])
        self.assertEqual(by["c"]["citations"], ["KB-300"])
        self.assertTrue(by["d"]["used_fallback"])

    def test_stages_run_separately(self):
        tmp, load = run_pipeline(SAMPLE_KB, SAMPLE_Q)
        before = load("answers.json")
        p = Paths(tmp / "kb.json", tmp / "q.json", tmp)
        for stage in ("retrieve", "generate", "validate", "summary"):
            run(p, stage)
        self.assertEqual(load("answers.json"), before, "pipeline must be replayable")


class Gate(unittest.TestCase):
    """The gate must catch ungrounded drafts and convert them to fallbacks."""

    def setUp(self):
        self.tmp, load = run_pipeline(SAMPLE_KB, SAMPLE_Q)
        self.retrieval = {r["query_id"]: r for r in load("retrieval_results.json")}
        self.rq1 = self.retrieval["Q1"]
        self.ids = list(dict.fromkeys(r["doc_id"] for r in self.rq1["results"]))

    def draft(self, answer, citations, used_fallback=False):
        return {"query_id": "Q1", "question": "q", "retrieved_doc_ids": self.ids,
                "answer": answer, "citations": citations, "used_fallback": used_fallback}

    def assert_converted(self, d, expect_substring):
        issues = validate_answer(d, self.rq1)
        self.assertTrue(any(expect_substring in i for i in issues), issues)
        final = finalize(d, issues, self.ids)
        self.assertTrue(final["used_fallback"])
        self.assertEqual(final["answer"], FALLBACK)
        self.assertEqual(final["citations"], [])

    def test_grounded_answer_passes(self):
        d = self.draft("Support agents cannot bypass a manual review. [D2]", ["D2"])
        self.assertEqual(validate_answer(d, self.rq1), [])

    def test_hallucinated_claim(self):
        self.assert_converted(self.draft(
            "Support can approve your withdrawal instantly after a phone call. [D2]", ["D2"]), "unsupported claim")

    def test_invented_number(self):
        self.assert_converted(self.draft(
            "Manual review of withdrawals is finished within 48 hours. [D2]", ["D2"]), "numbers")

    def test_negation_flip(self):
        self.assert_converted(self.draft(
            "Support agents can bypass a manual review. [D2]", ["D2"]), "negation mismatch")

    def test_missing_citation(self):
        self.assert_converted(self.draft("Support agents cannot bypass a manual review.", []), "no citations")

    def test_citation_not_retrieved(self):
        not_retrieved = next(d["doc_id"] for d in SAMPLE_KB if d["doc_id"] not in self.ids)
        self.assert_converted(self.draft(
            f"Support agents cannot bypass a manual review. [{not_retrieved}]", [not_retrieved]), "not retrieved")

    def test_uncited_trailing_text(self):
        self.assert_converted(self.draft(
            "Support agents cannot bypass a manual review. [D2] We will refund all fees.", ["D2"]), "uncited text")

    def test_end_to_end_conversion_via_draft_file(self):
        """Tamper with answers_draft.json, re-run the validate stage, check final outputs."""
        drafts = json.loads((self.tmp / "answers_draft.json").read_text())
        drafts[0]["answer"] = "Withdrawals are always approved within 24 hours. [" + drafts[0]["retrieved_doc_ids"][0] + "]"
        drafts[0]["citations"] = [drafts[0]["retrieved_doc_ids"][0]]
        drafts[0]["used_fallback"] = False
        (self.tmp / "answers_draft.json").write_text(json.dumps(drafts))
        run(Paths(self.tmp / "kb.json", self.tmp / "q.json", self.tmp), "validate")
        final = json.loads((self.tmp / "answers.json").read_text())[0]
        rep = json.loads((self.tmp / "validation_report.json").read_text())[0]
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["action"], "converted_to_fallback")
        self.assertTrue(final["used_fallback"])
        self.assertEqual(final["answer"], FALLBACK)


if __name__ == "__main__":
    unittest.main()
