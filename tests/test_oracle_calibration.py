"""Model-free tests for the caption/frame oracle-calibration runner and analysis.

No model, network, GPU, dataset or credential is used. Real image files are tiny
synthetic PNGs; the answerer is an injected recording fake.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import experiments.oracle_calibration as cal  # noqa: E402

ANALYSIS_PATH = ROOT / "tools" / "analyze_oracle.py"


def load_analysis_module():
    spec = importlib.util.spec_from_file_location("reveal_analyze_oracle", ANALYSIS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def make_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), (10, 20, 30)).save(path, format="PNG")


def baseline_row(video_id: str, sample_idx: int, verdict: str, gold: str,
                 candidates: list[str], pred_letter: str = "A") -> dict:
    idx = ord(pred_letter) - ord("A")
    return {
        "video_id": video_id,
        "sample_idx": sample_idx,
        "question": f"question {sample_idx}?",
        "candidates": candidates,
        "question_type": "Synthetic",
        "gold_answer": gold,
        "pred_letter": pred_letter,
        "pred_text": candidates[idx],
        "correct": candidates[idx] == gold,
        "error": None,
        "trace_iters": [{"verdict": verdict}],
    }


def oracle_row(video_id: str, sample_idx: int, question: str, candidates: list[str],
               captions: list[str], frame_paths: list[str]) -> dict:
    return {
        "sample_idx": sample_idx,
        "video_id": video_id,
        "question": question,
        "candidates": candidates,
        "captions": captions,
        "frame_paths": frame_paths,
        "oracle_source": "Synthetic authorized annotation fixture",
        "target_time": {"note": "fixture target time; upstream schema not parsed"},
    }


class RecordingAnswerer:
    def __init__(self, answer: str = "A"):
        self.answer_letter = answer
        self.calls: list[dict] = []

    def answer(self, question, candidates, evidence_texts, **kwargs):
        self.calls.append({
            "question": question,
            "candidates": list(candidates),
            "evidence_texts": list(evidence_texts),
            "kwargs": kwargs,
        })
        return {"answer": self.answer_letter, "raw": self.answer_letter}


class OracleCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.baseline_path = self.root / "baseline.jsonl"
        self.oracle_path = self.root / "oracle.jsonl"
        self.baseline_rows = [
            baseline_row("v1", 1, "SUFFICIENT", "alpha", ["alpha", "beta"]),
            baseline_row("v1", 2, "SUFFICIENT", "alpha", ["alpha", "beta"], pred_letter="B"),
            baseline_row("v2", 3, "INSUFFICIENT", "gamma", ["gamma", "delta"]),
            baseline_row("v2", 4, "INSUFFICIENT", "gamma", ["gamma", "delta"], pred_letter="B"),
        ]
        write_jsonl(self.baseline_path, self.baseline_rows)
        self.frames = [self.root / "frames" / "f1.png", self.root / "frames" / "f2.png"]
        for frame in self.frames:
            make_png(frame)
        self.oracle_rows = []
        for row, frames in zip(self.baseline_rows, [[self.frames[0]], self.frames, [self.frames[1]], [self.frames[1]]]):
            self.oracle_rows.append(oracle_row(
                row["video_id"], row["sample_idx"], row["question"], row["candidates"],
                [f"gold caption for {row['sample_idx']}"], [str(p) for p in frames]))
        write_jsonl(self.oracle_path, self.oracle_rows)

    def _load_oracle(self):
        return cal.load_oracle_rows(self.oracle_path)

    def _execute(self, answerer=None, arms=cal.DEFAULT_ARMS):
        answerer = answerer or RecordingAnswerer()
        meta, rows = cal.execute_calibration(
            cal.read_jsonl(self.baseline_path)["rows"], self._load_oracle(), answerer,
            arms=arms, baseline_path=str(self.baseline_path), oracle_path=str(self.oracle_path))
        return answerer, meta, rows

    def test_plan_is_model_free_and_reports_fixed_groups(self):
        baseline = cal.read_jsonl(self.baseline_path)["rows"]
        plan = cal.plan_calibration(baseline, self._load_oracle())
        self.assertEqual(plan["fixed_group_sizes"], {"SUFFICIENT": 2, "INSUFFICIENT": 2})
        self.assertEqual(plan["groups"]["SUFFICIENT"]["caption_ready"], 2)
        self.assertEqual(plan["groups"]["SUFFICIENT"]["frame_ready"], 2)
        self.assertEqual(plan["groups"]["INSUFFICIENT"]["frame_ready"], 2)
        self.assertEqual(plan["model_loaded"], False)

    def test_execute_passes_captions_only_and_real_frames_separately(self):
        answerer, meta, rows = self._execute()
        self.assertEqual(len(rows), 4)
        # 4 samples x 2 arms.
        self.assertEqual(len(answerer.calls), 8)
        caption_calls = [c for c in answerer.calls if not c["kwargs"]["keyframe_images"]]
        frame_calls = [c for c in answerer.calls if c["kwargs"]["keyframe_images"]]
        self.assertEqual(len(caption_calls), 4)
        self.assertEqual(len(frame_calls), 4)
        for call in caption_calls:
            self.assertTrue(call["evidence_texts"])
        for call in answerer.calls:
            joined = json.dumps({k: v for k, v in call.items() if k != "kwargs"}, default=str)
            self.assertNotIn("gold_answer", joined)
            self.assertNotIn("gold_answer", call["kwargs"])
        ok = [r for r in rows if r["status"] == "ok"]
        self.assertEqual(len(ok), 4)

    def test_forbidden_gold_field_is_rejected_before_model_call(self):
        bad = dict(self.oracle_rows[0])
        bad["gold_answer"] = "alpha"
        write_jsonl(self.oracle_path, [bad] + self.oracle_rows[1:])
        answerer = RecordingAnswerer()
        _, meta, rows = self._execute(answerer)
        self.assertEqual(len(answerer.calls), 6)  # bad row's two arms not run
        self.assertIn("invalid_oracle_row", [e["code"] for r in rows for e in r["errors"]])
        for call in answerer.calls:
            self.assertNotIn("gold_answer", " ".join(call["evidence_texts"]))
            self.assertNotIn("gold_answer", call["kwargs"])

    def test_caption_equal_to_gold_is_warning_not_rejection(self):
        # Equality alone is not proof of leakage: a valid annotation could be exactly
        # the short string "alpha". The row must still run; the risk is explicit.
        self.oracle_rows[0]["captions"] = ["alpha"]
        write_jsonl(self.oracle_path, self.oracle_rows)
        plan = cal.plan_calibration(cal.read_jsonl(self.baseline_path)["rows"],
                                    self._load_oracle())
        self.assertEqual(plan["warning_counts"].get("caption_equals_gold_answer"), 1)
        self.assertNotIn("caption_equals_gold_answer", plan["error_counts"])
        answerer = RecordingAnswerer()
        _, meta, rows = self._execute(answerer)
        rec = next(r for r in rows if r["sample_idx"] == 1)
        self.assertEqual(rec["warnings"][0]["code"], "caption_equals_gold_answer")
        self.assertFalse(rec["errors"])
        self.assertEqual(rec["status"], "ok")
        self.assertEqual(rec["arms"]["caption_only"]["status"], "ok")
        self.assertEqual(len(answerer.calls), 8)
        self.assertIn("NOT treated as proof of leakage", meta["protocol_notice"])
        self.assertIn("caption_equals_gold_answer", meta["plan"]["warning_counts"])
        out = self.root / "warning-results.jsonl"
        write_jsonl(out, [meta, *rows])
        report = load_analysis_module().analyze(out, self.baseline_path)
        self.assertTrue(report["validation"]["comparable"])
        self.assertEqual(report["warnings_or_risks"]["by_code"]["caption_equals_gold_answer"], 1)
        self.assertEqual(report["fixed_groups"]["SUFFICIENT"]["arms"]["caption_only"]["paired_n"], 2)

    def test_identity_mismatch_is_explicit_and_not_run(self):
        self.oracle_rows[0]["question"] = "a different question?"
        write_jsonl(self.oracle_path, self.oracle_rows)
        answerer = RecordingAnswerer()
        _, meta, rows = self._execute(answerer)
        rec = next(r for r in rows if r["sample_idx"] == 1)
        self.assertEqual(rec["status"], "error")
        self.assertEqual(rec["errors"][0]["code"], "identity_question_mismatch")
        self.assertEqual(len(answerer.calls), 6)
        self.assertFalse(rec["arms"])

    def test_missing_or_unreadable_frames_are_reported_not_dropped(self):
        self.oracle_rows[0]["frame_paths"] = [str(self.root / "nope.png")]
        write_jsonl(self.oracle_path, self.oracle_rows)
        answerer = RecordingAnswerer()
        _, meta, rows = self._execute(answerer)
        rec = next(r for r in rows if r["sample_idx"] == 1)
        self.assertEqual(rec["arms"]["caption_only"]["status"], "ok")
        self.assertEqual(rec["arms"]["caption_frame"]["status"], "missing_images")
        self.assertIn("missing_frames", rec["arms"]["caption_frame"])
        # caption arm still ran, frame arm did not.
        self.assertEqual(len(answerer.calls), 7)

    def test_empty_frame_paths_fail_frame_arm(self):
        for row in self.oracle_rows:
            row["frame_paths"] = []
        write_jsonl(self.oracle_path, self.oracle_rows)
        answerer = RecordingAnswerer()
        _, _, rows = self._execute(answerer)
        for rec in rows:
            self.assertEqual(rec["arms"]["caption_frame"]["status"], "missing_images")
            self.assertEqual(rec["status"], "partial")
        self.assertEqual(len(answerer.calls), 4)

    def test_omitted_oracle_row_keeps_baseline_group_denominator(self):
        write_jsonl(self.oracle_path, self.oracle_rows[1:])  # drop sample_idx 1
        answerer = RecordingAnswerer()
        _, _, rows = self._execute(answerer)
        missing = [r for r in rows if any(e["code"] == "missing_oracle_row" for e in r["errors"])]
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0]["sample_idx"], 1)
        self.assertFalse(missing[0]["arms"])
        # analysis must still report the full fixed group size, with a smaller pair set.
        out = self.root / "results.jsonl"
        meta, rows2 = cal.execute_calibration(
            cal.read_jsonl(self.baseline_path)["rows"], self._load_oracle(), answerer,
            baseline_path=str(self.baseline_path), oracle_path=str(self.oracle_path))
        write_jsonl(out, [meta, *rows2])
        report = load_analysis_module().analyze(out, self.baseline_path)
        self.assertEqual(report["fixed_groups"]["SUFFICIENT"]["baseline_n"], 2)
        self.assertEqual(report["fixed_groups"]["SUFFICIENT"]["arms"]["caption_only"]["paired_n"], 1)
        self.assertGreaterEqual(report["missing_or_failed"]["by_code"]["missing_oracle_row"], 1)

    def test_analysis_paired_delta_and_group_correspondence(self):
        answerer = RecordingAnswerer("B")  # always B: sufficient baseline A correct, B wrong
        _, meta, rows = self._execute(answerer)
        out = self.root / "results.jsonl"
        write_jsonl(out, [meta, *rows])
        mod = load_analysis_module()
        report = mod.analyze(out, self.baseline_path)
        self.assertTrue(report["validation"]["comparable"])
        self.assertTrue(report["validation"]["baseline_hash_match"])
        sufficient = report["fixed_groups"]["SUFFICIENT"]
        self.assertEqual(sufficient["baseline_n"], 2)
        capt = sufficient["arms"]["caption_only"]
        self.assertEqual(capt["paired_n"], 2)
        self.assertAlmostEqual(capt["baseline_accuracy_paired"], 0.5)
        self.assertAlmostEqual(capt["oracle_accuracy_paired"], 0.0)
        self.assertAlmostEqual(capt["paired_delta"], -0.5)
        self.assertTrue(capt["paired_valid"])

    def test_analysis_detects_regrouping_and_identity_mismatch(self):
        answerer = RecordingAnswerer()
        _, meta, rows = self._execute(answerer)
        rows[0] = dict(rows[0])
        rows[0]["baseline"] = dict(rows[0]["baseline"], group="INSUFFICIENT")
        rows[1] = dict(rows[1])
        rows[1]["question"] = "tampered question?"
        out = self.root / "results.jsonl"
        write_jsonl(out, [meta, *rows])
        report = load_analysis_module().analyze(out, self.baseline_path)
        self.assertFalse(report["validation"]["comparable"])
        self.assertEqual(len(report["validation"]["group_mismatches"]), 1)
        self.assertEqual(len(report["validation"]["identity_mismatches"]), 1)
        self.assertFalse(report["fixed_groups"]["SUFFICIENT"]["arms"]["caption_only"]["paired_valid"])

    def test_analysis_detects_baseline_hash_mismatch(self):
        answerer = RecordingAnswerer()
        _, meta, rows = self._execute(answerer)
        out = self.root / "results.jsonl"
        write_jsonl(out, [meta, *rows])
        other = self.root / "other-baseline.jsonl"
        write_jsonl(other, self.baseline_rows[:1])
        report = load_analysis_module().analyze(out, other)
        self.assertFalse(report["validation"]["baseline_hash_match"])
        self.assertFalse(report["validation"]["comparable"])

    def test_cli_help_does_not_import_model_stack(self):
        code = (
            "import sys; sys.argv=['x','--help']\n"
            "import experiments.oracle_calibration as m\n"
            "try:\n"
            "    m.main(['--help'])\n"
            "except SystemExit as exc:\n"
            "    assert exc.code == 0, exc.code\n"
            "bad=[k for k in sys.modules if k.startswith(('torch','transformers')) "
            "or k=='src.clients.vlm_client']\n"
            "assert not bad, bad\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("usage:", proc.stdout)

    def test_cli_plan_does_not_import_model_stack(self):
        code = (
            "import sys\n"
            "import experiments.oracle_calibration as m\n"
            f"rc=m.main(['--baseline',{str(self.baseline_path)!r},'--oracle',{str(self.oracle_path)!r}])\n"
            "assert rc==0, rc\n"
            "bad=[k for k in sys.modules if k.startswith(('torch','transformers')) "
            "or k=='src.clients.vlm_client']\n"
            "assert not bad, bad\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"mode": "plan"', proc.stdout)

    def test_cli_plan_writes_plan_out(self):
        plan_out = self.root / "plan.json"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cal.main(["--baseline", str(self.baseline_path), "--oracle",
                           str(self.oracle_path), "--plan-out", str(plan_out)])
        self.assertEqual(rc, 0)
        plan = json.loads(plan_out.read_text())
        self.assertEqual(plan["fixed_group_sizes"], {"SUFFICIENT": 2, "INSUFFICIENT": 2})
        self.assertFalse(plan["model_loaded"])

    def test_execute_refuses_to_overwrite_baseline(self):
        with self.assertRaises(SystemExit):
            cal.main(["--baseline", str(self.baseline_path), "--oracle", str(self.oracle_path),
                      "--execute", "--out", str(self.baseline_path),
                      "--vlm-api-url", "http://127.0.0.1:1", "--vlm-api-model", "fake"])

    def test_plan_records_orphan_and_malformed_oracle_rows(self):
        extra = oracle_row("v9", 99, "orphan?", ["x", "y"], ["caption"], [])
        bad = dict(self.oracle_rows[0])
        bad.pop("captions")
        write_jsonl(self.oracle_path, self.oracle_rows + [extra, bad])
        plan = cal.plan_calibration(cal.read_jsonl(self.baseline_path)["rows"],
                                    self._load_oracle())
        self.assertEqual(plan["n_orphan_oracle_rows"], 1)
        codes = plan["error_counts"]
        self.assertIn("oracle_not_in_baseline", codes)
        self.assertIn("invalid_oracle_row", codes)


if __name__ == "__main__":
    unittest.main()
