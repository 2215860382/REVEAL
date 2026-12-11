"""Model-free tests for the extracted historical direct-sufficiency verifier arm."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from experiments.verifier_sources import (
    DIRECT_SUFFICIENCY_PROMPT,
    HISTORICAL_GENERIC_CRITERION_STATUS,
    HISTORICAL_GENERIC_SINGLE_CRITERION_DESCRIPTION,
    DirectSufficiencyVerifier,
    format_evidence,
)

ROOT = Path(__file__).resolve().parents[1]


class FakeLLM:
    def __init__(self, response: dict):
        self.response = json.dumps(response)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.response


class DirectSufficiencyVerifierTests(unittest.TestCase):
    def test_exact_prompt_and_evidence_format(self):
        self.assertIn("no scoring rubric", DIRECT_SUFFICIENCY_PROMPT)
        self.assertIn('"sufficient": true|false', DIRECT_SUFFICIENCY_PROMPT)
        self.assertNotIn("http://", DIRECT_SUFFICIENCY_PROMPT.lower())
        self.assertEqual(format_evidence([]), "(no evidence retrieved yet)")
        self.assertEqual(format_evidence(["a", "b"]), "[E1] a\n[E2] b")

    def test_sufficient_result_contract(self):
        llm = FakeLLM({"sufficient": True, "missing_evidence_analysis": "ignored"})
        verifier = DirectSufficiencyVerifier(llm)
        result = verifier.verify("q?", ["one", "two"], ["evidence"])
        self.assertEqual(result["label"], "SUFFICIENT")
        self.assertEqual(result["rubric_criteria_scores"], {})
        self.assertEqual(result["rubric_score"], 1.0)
        self.assertIsNone(result["missing_evidence_analysis"])
        messages, kwargs = llm.calls[0]
        self.assertEqual(messages[0]["content"], DIRECT_SUFFICIENCY_PROMPT)
        self.assertIn("Question: q?", messages[1]["content"])
        self.assertIn("(A) one", messages[1]["content"])
        self.assertIn("[E1] evidence", messages[1]["content"])
        self.assertEqual(kwargs["max_new_tokens"], 300)
        self.assertFalse(kwargs["enable_thinking"])

    def test_insufficient_result_keeps_missing_gap(self):
        llm = FakeLLM({"sufficient": False, "missing_evidence_analysis": "  find the red car  "})
        result = DirectSufficiencyVerifier(llm).verify("q?", ["a"], [])
        self.assertEqual(result["label"], "INSUFFICIENT")
        self.assertEqual(result["rubric_score"], 0.0)
        self.assertEqual(result["missing_evidence_analysis"], "find the red car")
        self.assertIn("(no evidence retrieved yet)", llm.calls[0][0][1]["content"])

    def test_generic_source_is_marked_incomplete_not_runnable(self):
        self.assertIn("directly address the question", HISTORICAL_GENERIC_SINGLE_CRITERION_DESCRIPTION)
        self.assertTrue(HISTORICAL_GENERIC_CRITERION_STATUS.startswith("description_only"))
        self.assertIn("score boundaries", HISTORICAL_GENERIC_CRITERION_STATUS)

    def test_source_contains_no_private_endpoint_or_home_path(self):
        text = (ROOT / "experiments" / "verifier_sources.py").read_text(encoding="utf-8")
        self.assertNotIn("http://", text)
        self.assertNotIn("https://", text)
        self.assertNotIn("/home/", text)
        self.assertNotIn("127." + "0.0.1", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
