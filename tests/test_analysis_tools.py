"""Model-free tests for tools/analyze_results.py using synthetic JSONL fixtures."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_analysis_module():
    path = ROOT / "tools" / "analyze_results.py"
    spec = importlib.util.spec_from_file_location("reveal_analyze_results", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


class AnalyzeResultsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.module = load_analysis_module()

    def _fixture(self) -> Path:
        rows = [
            {"record_type": "header", "benchmark": "synthetic", "pipeline": "reveal_27b"},
            {"video_id": "v1", "sample_idx": 1, "correct": True, "question_type": "Action",
             "pred_letter": "A", "pred_text": "a", "gold_answer": "a", "error": None,
             "elapsed": 10.0,
             "trace_iters": [
                 {"verdict": "SUFFICIENT", "rubric_criteria_scores": {
                     "A": {"coverage": 1.0}, "B": {"coverage": 1.0, "specificity": 0.0}}}
             ]},
            {"video_id": "v2", "sample_idx": 2, "correct": False, "question_type": "Action",
             "pred_letter": "B", "pred_text": "b", "gold_answer": "a", "error": None,
             "elapsed": 20.0,
             "trace_iters": [
                 {"verdict": "INSUFFICIENT", "rubric_criteria_scores": {"A": {"coverage": 0.0}}},
                 {"verdict": "INSUFFICIENT", "rubric_criteria_scores": {"A": {"coverage": 0.5}}},
                 {"verdict": "INSUFFICIENT", "rubric_criteria_scores": {"A": {"coverage": 0.5}}},
             ]},
            {"video_id": "v3", "sample_idx": 3, "correct": True, "question_type": "Counting",
             "pred_letter": "C", "pred_text": "c", "gold_answer": "c", "error": None,
             "elapsed": 30.0, "trace_iters": []},
            {"video_id": "v4", "sample_idx": 4, "correct": False, "question_type": "Counting",
             "pred_letter": "", "pred_text": "", "gold_answer": "c",
             "error": "500 Server Error", "elapsed": 40.0, "trace_iters": None},
            {"video_id": "v5", "sample_idx": 5, "question_type": "Action",
             "pred_letter": "A", "pred_text": "a", "gold_answer": "a", "error": None,
             "elapsed": 50.0,
             "trace_iters": [
                 {"verdict": "SUFFICIENT", "rubric_criteria_scores": {"A": {"coverage": 1.0}}},
                 {"verdict": "SUFFICIENT", "rubric_criteria_scores": {"A": {"coverage": 1.0}}},
             ]},
        ]
        path = self.root / "results.jsonl"
        write_jsonl(path, rows)
        return path

    def test_summary_uses_only_present_fields(self):
        report = self.module.summarize_records("synthetic", self._fixture())
        self.assertEqual(report["n_records"], 5)
        self.assertEqual(report["n_errors"], 1)
        self.assertEqual(report["n_scored"], 4)
        self.assertEqual(report["n_correct_all"], 3)
        self.assertEqual(report["n_correct_scored"], 3)
        self.assertAlmostEqual(report["accuracy_all"], 0.6)
        self.assertAlmostEqual(report["accuracy_scored"], 0.75)
        self.assertEqual(report["iterations"]["available"], 4)
        self.assertEqual(report["iterations"]["missing"], 1)
        self.assertEqual(report["iterations"]["distribution"], {"0": 1, "1": 1, "2": 1, "3": 1})
        self.assertAlmostEqual(report["iterations"]["mean_rounds"], 1.5)
        # Formula: 2 + 2*rounds for rounds 1, 3, 0, 2 -> 4, 8, 2, 6 with mean 5.
        self.assertEqual(report["estimated_llm_calls_formula"]["kind"],
                         "formula_estimate_not_measured")
        self.assertAlmostEqual(report["estimated_llm_calls_formula"]["mean_per_question"], 5.0)
        self.assertEqual(report["estimated_llm_calls_formula"]["total"], 20.0)
        self.assertEqual(report["by_question_type"]["Action"]["n"], 3)
        self.assertAlmostEqual(report["by_question_type"]["Action"]["accuracy_all"], 2 / 3)
        self.assertEqual(report["by_question_type"]["Counting"]["n"], 2)
        self.assertAlmostEqual(report["by_question_type"]["Counting"]["accuracy_all"], 0.5)
        self.assertAlmostEqual(report["by_question_type"]["Counting"]["accuracy_scored"], 1.0)
        self.assertEqual(report["final_verdicts"]["SUFFICIENT"]["n"], 2)
        self.assertAlmostEqual(report["active_criteria"]["mean"], 4 / 3, places=6)
        self.assertAlmostEqual(report["per_question_elapsed_seconds"]["mean"], 30.0)
        self.assertEqual(report["per_question_elapsed_seconds"]["sum_of_per_question_latencies"], 150.0)
        self.assertEqual(report["question_identity"]["missing_ids"], 0)
        self.assertEqual(report["duplicate_sample_idx"]["duplicate_index_count"], 0)
        self.assertEqual(report["missing_fields"], [])

    def test_summary_reports_missing_schema_without_inventing_values(self):
        path = self.root / "partial.jsonl"
        write_jsonl(path, [{"video_id": "v", "sample_idx": 1, "question_type": "T"}])
        report = self.module.summarize_records("partial", path)
        self.assertIsNone(report["accuracy_all"])
        self.assertIsNone(report["accuracy_scored"])
        self.assertIsNone(report["iterations"]["mean_rounds"])
        self.assertIsNone(report["estimated_llm_calls_formula"]["mean_per_question"])
        self.assertIn("correct_or_pred_text+gold_answer", report["missing_fields"])
        self.assertIn("trace_iters", report["missing_fields"])
        self.assertIn("elapsed", report["missing_fields"])

    def test_repeats_are_explicit_and_run_level(self):
        first = self._fixture()
        second = self.root / "second.jsonl"
        write_jsonl(second, [
            {"record_type": "header", "benchmark": "synthetic"},
            *[
                {"video_id": f"v{i}", "sample_idx": i, "correct": True,
                 "question_type": ("Action" if i in (1, 2, 5) else "Counting"),
                 "pred_letter": "A", "pred_text": "a", "gold_answer": "a", "error": None,
                 "elapsed": 1.0, "trace_iters": [{"verdict": "SUFFICIENT"}]}
                for i in range(1, 6)
            ],
        ])
        report = self.module.summarize_repeats(
            [("run1", first), ("run2", second)], benchmark="synthetic"
        )
        self.assertEqual(report["n_runs"], 2)
        self.assertEqual(report["kind"], "explicit_run_group_not_inferred")
        self.assertTrue(report["comparable"])
        self.assertEqual(report["comparability_reason"], "same_question_ids")
        self.assertAlmostEqual(report["accuracy_all"]["mean"], 0.8)
        self.assertAlmostEqual(report["accuracy_all"]["worst"], 0.6)
        self.assertAlmostEqual(report["accuracy_scored"]["mean"], 0.875)
        self.assertAlmostEqual(report["accuracy_scored"]["worst"], 0.75)
        self.assertEqual(report["by_question_type"]["Action"]["n_runs"], 2)

    def test_pairs_use_fixed_tau_and_do_not_emit_a_sweep_optimum(self):
        path = self.root / "pairs.jsonl"
        write_jsonl(path, [
            {"pair_id": "p1", "question_type": "T1", "weak_score": 0.50, "strong_score": 0.65},
            {"pair_id": "p2", "question_type": "T1", "weak_score": 0.60, "strong_score": 0.70},
            {"pair_id": "p3", "question_type": "T2", "weak_score": 0.80, "strong_score": 0.90},
            {"pair_id": "p4", "question_type": "T2", "weak_score": None, "strong_score": 0.9},
            {"pair_id": "p5", "question_type": "T2", "weak_score": float("nan"), "strong_score": 0.9},
        ])
        report = self.module.summarize_pairs("pairs", path, tau=0.7)
        self.assertEqual(report["threshold"], 0.7)
        self.assertEqual(report["threshold_source"], "fixed_cli_default_0.7_no_sweep")
        self.assertEqual(report["n_pairs"], 5)
        self.assertEqual(report["n_valid"], 3)
        self.assertEqual(report["n_missing_scores"], 2)
        self.assertEqual(report["n_separated"], 1)
        self.assertAlmostEqual(report["separation_rate"], 1 / 3)
        self.assertAlmostEqual(report["strong_accept_rate"], 2 / 3)
        self.assertAlmostEqual(report["weak_reject_rate"], 2 / 3)
        self.assertEqual(report["by_question_type"]["T1"]["separated"], 1)
        self.assertNotIn("best_threshold", report)
        self.assertIn("no_sweep", report["threshold_source"])

    def test_duplicate_sample_idx_is_not_double_counted_by_default(self):
        path = self.root / "duplicates.jsonl"
        write_jsonl(path, [
            {"record_type": "header", "benchmark": "synthetic"},
            {"video_id": "v1", "sample_idx": 7, "correct": True, "question_type": "Action",
             "pred_letter": "A", "pred_text": "a", "gold_answer": "a", "error": None,
             "elapsed": 1.0, "trace_iters": []},
            {"video_id": "v1", "sample_idx": 7, "correct": False, "question_type": "Action",
             "pred_letter": "B", "pred_text": "b", "gold_answer": "a", "error": None,
             "elapsed": 1.0, "trace_iters": []},
        ])
        with self.assertRaisesRegex(ValueError, "duplicate sample_idx"):
            self.module.summarize_records("duplicates", path)
        first = self.module.summarize_records("duplicates", path, duplicate_policy="first")
        self.assertEqual(first["n_records"], 1)
        self.assertEqual(first["n_correct_all"], 1)
        self.assertEqual(first["duplicate_sample_idx"]["excluded_records"], 1)
        dropped = self.module.summarize_records("duplicates", path, duplicate_policy="drop")
        self.assertEqual(dropped["n_records"], 0)
        self.assertEqual(dropped["duplicate_sample_idx"]["excluded_records"], 2)

    def test_same_file_under_two_labels_is_rejected_as_repeat(self):
        path = self._fixture()
        with self.assertRaisesRegex(ValueError, "same file|identical file content"):
            self.module.summarize_repeats([("run1", path), ("run2", path)])

    def test_identical_file_copy_is_rejected_as_repeat(self):
        path = self._fixture()
        copy = self.root / "copy.jsonl"
        copy.write_bytes(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "identical file content"):
            self.module.summarize_repeats([("run1", path), ("copy", copy)])

    def test_different_question_sets_are_not_aggregated(self):
        first = self._fixture()
        subset = self.root / "subset.jsonl"
        write_jsonl(subset, [
            {"record_type": "header", "benchmark": "synthetic"},
            {"video_id": "v1", "sample_idx": 1, "correct": True, "question_type": "Action",
             "pred_letter": "A", "pred_text": "a", "gold_answer": "a", "error": None,
             "elapsed": 1.0, "trace_iters": []},
        ])
        report = self.module.summarize_repeats([("full", first), ("subset", subset)])
        self.assertFalse(report["comparable"])
        self.assertEqual(report["comparability_reason"], "different_question_sets")
        self.assertIsNone(report["accuracy_all"]["mean"])
        self.assertEqual(report["accuracy_all"]["n_runs"], 2)
        self.assertEqual(report["by_question_type"], {})

    def test_missing_question_ids_prevent_same_sample_claim(self):
        first = self.root / "no_ids_a.jsonl"
        second = self.root / "no_ids_b.jsonl"
        row_a = {"video_id": "v", "correct": True, "question_type": "T",
                 "pred_letter": "A", "pred_text": "a", "gold_answer": "a",
                 "error": None, "elapsed": 1.0, "trace_iters": []}
        row_b = dict(row_a, elapsed=2.0)
        write_jsonl(first, [{"record_type": "header"}, row_a])
        write_jsonl(second, [{"record_type": "header"}, row_b])
        report = self.module.summarize_repeats([("a", first), ("b", second)])
        self.assertFalse(report["comparable"])
        self.assertEqual(report["comparability_reason"], "missing_question_ids")
        self.assertIsNone(report["accuracy_all"]["mean"])
        self.assertTrue(report["warnings"])

    def test_cli_writes_json_and_is_model_free(self):
        source = self._fixture()
        out = self.root / "summary.json"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "analyze_results.py"),
             "summary", f"fixture={source}", "--json-out", str(out)],
            cwd=ROOT, env=env, text=True, capture_output=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("accuracy_all", result.stdout)
        payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(payload["label"], "fixture")
        self.assertEqual(payload["n_records"], 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
