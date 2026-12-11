"""Model-free tests for the verifier-off evidence-volume study and analysis.

No model, network, GPU, dataset or private path is used. Retrieval/planner/
answerer clients are fakes; all assertions are about the study contract:
whole-question caps, dedup/exclusion, identity preservation, model-free
help/plan, and strict comparison rules.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import experiments.evidence_volume as ev  # noqa: E402


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FakeBank:
    def __init__(self, n: int = 40, duplicate_ids: bool = False):
        self.chunks = []
        for i in range(n):
            chunk_id = 0 if duplicate_ids and i < 3 else i
            self.chunks.append(SimpleNamespace(
                chunk_id=chunk_id,
                memory_text=f"chunk {i}",
                v_text=[1.0, 0.0],
                start_time=float(i),
                end_time=float(i + 1),
                asr="",
            ))
        self.l2_chunks = []
        self.l3_chunks = []

    def memory_texts(self, with_time=False, with_asr=False, **_):
        out = []
        for c in self.chunks:
            text = c.memory_text
            if with_time:
                text = f"[{c.start_time:.0f}s-{c.end_time:.0f}s] {text}"
            out.append(text)
        return out


class FakeEmbedder:
    def encode(self, texts):
        return [np.array([1.0, 0.0], dtype=np.float32) for _ in texts]


class FakeAnswerer:
    def __init__(self):
        self.calls = []

    def answer(self, question, candidates, evidence, **kwargs):
        self.calls.append((question, list(candidates), list(evidence), kwargs))
        return {"answer": "A", "raw": "A"}


class FakePlanner:
    def __init__(self, llm):
        self.llm = llm

    def decompose_iter0(self, question, candidates):
        return {"strategy": "query", "queries": [f"{question} sub1",
                                                f"{question} sub2",
                                                f"{question} sub3"]}


class EvidenceVolumeBudgetTests(unittest.TestCase):
    def test_defaults_scale_pool_for_large_k(self):
        budget = ev.resolve_volume_budget(20)
        self.assertGreaterEqual(budget["l1_pool_cap"], 20)
        self.assertGreaterEqual(budget["coarse_top_k"], 20)
        self.assertGreaterEqual(
            budget["l1_pool_cap"] + budget["l2_cap"] + budget["l3_cap"], 20)

    def test_explicit_small_pool_is_rejected_not_silently_capped(self):
        with self.assertRaisesRegex(ev.EvidenceVolumeError, "silently cap|smaller than k"):
            ev.resolve_volume_budget(30, l1_pool_cap=8, l2_cap=4, l3_cap=2)
        with self.assertRaisesRegex(ev.EvidenceVolumeError, "smaller than k"):
            ev.resolve_volume_budget(20, l1_pool_cap=10, l2_cap=10, l3_cap=10)
        with self.assertRaisesRegex(ev.EvidenceVolumeError, "coarse_top_k"):
            ev.resolve_volume_budget(20, coarse_top_k=8)

    def test_k_parsing_rejects_duplicates_and_bad_values(self):
        self.assertEqual(ev.parse_k_values("8,4,16"), [4, 8, 16])
        with self.assertRaisesRegex(ev.EvidenceVolumeError, "duplicate k"):
            ev.parse_k_values("4,4")
        with self.assertRaisesRegex(ev.EvidenceVolumeError, "positive"):
            ev.parse_k_values("0,4")


class EvidenceVolumeLoopTests(unittest.TestCase):
    def _run(self, *, k, n=40, strategy="question", dedup=None, retrieve_fn=None,
             duplicate_ids=False):
        bank = FakeBank(n=n, duplicate_ids=duplicate_ids)
        answerer = FakeAnswerer()
        result = ev.run_evidence_volume(
            "Q?",
            ["a", "b"],
            bank,
            FakeEmbedder(),
            answerer,
            llm=object(),
            k=k,
            strategy=strategy,
            evidence_dedup_threshold=dedup,
            retrieve_fn=retrieve_fn,
            planner_factory=FakePlanner if strategy == "decompose" else None,
        )
        return result, answerer

    def test_k_is_whole_question_cap_above_14(self):
        result, answerer = self._run(k=20, n=40)
        self.assertEqual(result["actual_n_evidence"], 20)
        self.assertEqual(len(result["evidence_chunk_ids"]), 20)
        self.assertEqual(len(set(result["evidence_chunk_ids"])), 20)
        self.assertEqual(len(answerer.calls[0][2]), 20)
        self.assertEqual(result["requested_k"], 20)
        self.assertGreaterEqual(result["volume_budget"]["l1_pool_cap"], 20)

    def test_dedup_and_duplicate_ids_are_not_double_counted(self):
        result, _ = self._run(k=10, n=20, dedup=0.9)
        # All fake vectors are identical; near-duplicate filtering keeps one.
        self.assertEqual(result["actual_n_evidence"], 1)
        self.assertEqual(len(result["evidence_chunk_ids"]), 1)

        result, _ = self._run(k=10, n=20, dedup=None, duplicate_ids=True)
        ids = result["evidence_chunk_ids"]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(result["actual_n_evidence"], len(ids))

    def test_decompose_subqueries_share_one_k(self):
        calls = []

        def retrieve_fn(query, bank, embedder, coarse_top_k, final_top_k,
                        exclude_ids, **kwargs):
            calls.append((query, final_top_k, set(exclude_ids)))
            start = len(exclude_ids)
            ids = list(range(start, start + final_top_k))
            ids = [i for i in ids if i not in exclude_ids][:final_top_k]
            return ([f"ev {i}" for i in ids], ids,
                    [[1.0, 0.0] for _ in ids])

        result, answerer = self._run(
            k=5, n=30, strategy="decompose", dedup=None, retrieve_fn=retrieve_fn)
        self.assertEqual(result["strategy"], "decompose")
        self.assertEqual(len(result["queries"]), 3)
        # The three queries together may add only 5 chunks, never 3*5.
        self.assertLessEqual(result["actual_n_evidence"], 5)
        self.assertEqual(len(answerer.calls[0][2]), result["actual_n_evidence"])
        self.assertEqual(len(set(result["evidence_chunk_ids"])),
                         result["actual_n_evidence"])

    def test_bank_smaller_than_k_reports_actual_count(self):
        result, _ = self._run(k=12, n=5)
        self.assertEqual(result["requested_k"], 12)
        self.assertEqual(result["actual_n_evidence"], 5)

    def test_record_preserves_identity_and_computes_correctness(self):
        sample = SimpleNamespace(
            video_id="vid-7", sample_idx=42, question="Which?", candidates=["x", "y"],
            answer="y", question_type="Action", uid="uid-42",
        )
        record = ev.build_result_record(
            sample,
            {"answer": "B", "actual_n_evidence": 3, "n_evidence_to_answer": 3,
             "evidence_chunk_ids": [1, 2, 3], "queries": ["Which?"],
             "volume_trace": []},
            k=4, strategy="question",
            budget=ev.resolve_volume_budget(4),
        )
        self.assertEqual(record["video_id"], "vid-7")
        self.assertEqual(record["sample_idx"], 42)
        self.assertEqual(record["uid"], "uid-42")
        self.assertEqual(record["question"], "Which?")
        self.assertEqual(record["candidates"], ["x", "y"])
        self.assertEqual(record["gold_answer"], "y")
        self.assertEqual(record["pred_letter"], "B")
        self.assertEqual(record["pred_text"], "y")
        self.assertTrue(record["correct"])
        self.assertEqual(record["k"], 4)
        self.assertEqual(record["actual_n_evidence"], 3)
        self.assertFalse(record["verifier_used"])
        self.assertFalse(record["rubric_used"])

        wrong = ev.build_result_record(
            sample, {"answer": "A", "actual_n_evidence": 1},
            k=4, strategy="question", budget=ev.resolve_volume_budget(4))
        self.assertFalse(wrong["correct"])


class EvidenceVolumeCLITests(unittest.TestCase):
    def _run(self, cmd, timeout=90):
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True,
                              text=True, timeout=timeout, check=False)

    def test_help_does_not_load_models(self):
        proc = self._run([sys.executable, "experiments/evidence_volume.py", "--help"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in ("--execute", "--strategy", "--k", "--out-dir"):
            self.assertIn(flag, proc.stdout)

    def test_plan_is_default_and_model_free(self):
        with mock.patch.object(ev, "_load_models",
                               side_effect=AssertionError("plan must not load models")):
            code = ev.main(["--plan", "--k", "4,8,16", "--strategy", "decompose"])
        self.assertEqual(code, 0)

    def test_plan_subprocess_lists_derived_caps(self):
        proc = self._run([sys.executable, "experiments/evidence_volume.py",
                          "--plan", "--k", "4,20", "--strategy", "question"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("evidence_volume plan", proc.stdout)
        self.assertIn("no models or datasets loaded", proc.stdout)
        self.assertIn("--execute", proc.stdout)

    def test_execute_requires_explicit_output_and_inputs(self):
        with self.assertRaises(ev.EvidenceVolumeError):
            ev.execute(ev._build_parser().parse_args(["--execute"]))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


def study_records(k: int, *, strategy: str = "question",
                  kinds: tuple[str, ...] = ("A", "B"),
                  corrects: tuple[bool, ...] = (True, False)) -> list[dict]:
    rows = [{"record_type": "header", "study_protocol": "evidence_volume_v1",
             "strategy": strategy, "k": k}]
    for i, (qtype, correct) in enumerate(zip(kinds, corrects)):
        rows.append({
            "study_protocol": "evidence_volume_v1",
            "pipeline": "evidence_volume",
            "strategy": strategy,
            "k": k,
            "video_id": "v1",
            "sample_idx": i,
            "question_type": qtype,
            "question": f"question {i}?",
            "candidates": ["a", "b"],
            "gold_answer": "a",
            "pred_letter": "A" if correct else "B",
            "pred_text": "a" if correct else "b",
            "correct": correct,
            "actual_n_evidence": k,
            "n_evidence_to_answer": k,
            "evidence_chunk_ids": list(range(k)),
            "volume_trace": [{"query": f"question {i}?", "n_admitted": k}],
            "error": None,
        })
    return rows


class EvidenceVolumeExecuteTests(unittest.TestCase):
    """Exercise the --execute orchestration with fake models (no network/GPU)."""

    def test_execute_writes_one_file_per_k_and_refuses_overwrite(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        cfg_path = root / "study.yaml"
        cfg_path.write_text(
            "benchmark:\n  name: lvbench\nmodels:\n  vlm:\n    model_path: ./models/x\n"
            "  llm:\n    model_path: ./models/x\n  embedder:\n    model_path: ./models/bge\n"
        )
        mem = root / "memory"
        (mem / "v1").mkdir(parents=True)
        (mem / "v1" / "narrative.json").write_text("{}")
        out = root / "out"
        sample = SimpleNamespace(
            video_id="v1", sample_idx=3, question="Q?", candidates=["a", "b"],
            answer="a", question_type="T",
        )
        cfg = {"benchmark": {"name": "lvbench"},
               "models": {"vlm": {"model_path": "x"}, "llm": {"model_path": "x"},
                          "embedder": {"model_path": "bge"}}}
        runtime = {"answerer": FakeAnswerer(), "embedder": FakeEmbedder(), "llm": None}
        argv = ["--execute", "--config", str(cfg_path), "--memory-dir", str(mem),
                "--out-dir", str(out), "--k", "4", "--strategy", "question",
                "--evidence-dedup-threshold", "0"]
        with mock.patch("src.config.load_config", return_value=cfg), \
             mock.patch("experiments.reveal_27b.load_samples", return_value=[sample]), \
             mock.patch.object(ev, "_load_models", return_value=runtime), \
             mock.patch("src.build_memory.core.bank_loader.load_bank",
                        return_value=FakeBank(n=6)):
            self.assertEqual(ev.main(argv), 0)
        rows = [json.loads(line) for line in (out / "k4.jsonl").read_text().splitlines()]
        self.assertEqual(rows[0]["record_type"], "header")
        self.assertEqual(rows[0]["verifier_used"], False)
        self.assertEqual(rows[1]["sample_idx"], 3)
        self.assertEqual(rows[1]["actual_n_evidence"], 4)
        self.assertTrue(rows[1]["correct"])
        self.assertTrue((out / "study_manifest.json").exists())

        # Same output dir: abort without overwriting the existing run.
        with mock.patch("src.config.load_config", return_value=cfg), \
             mock.patch("experiments.reveal_27b.load_samples", return_value=[sample]):
            self.assertEqual(ev.main(argv), 2)


class AnalyzeStudiesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tool = load_tool("analyze_studies")

    def _runs(self) -> list[tuple[str, Path]]:
        k4 = self.root / "k4.jsonl"
        k8 = self.root / "k8.jsonl"
        write_jsonl(k4, study_records(4, kinds=("A", "B"), corrects=(True, False)))
        write_jsonl(k8, study_records(8, kinds=("A", "B"), corrects=(True, True)))
        return [("k4", k4), ("k8", k8)]

    def test_compare_same_question_set_reports_type_deltas(self):
        report = self.tool.compare_runs(self._runs())
        self.assertTrue(report["comparable"])
        self.assertEqual(report["baseline"], "k4")
        self.assertEqual(report["question_ids"]["count"], 2)
        by_label = {run["label"]: run for run in report["runs"]}
        self.assertAlmostEqual(by_label["k4"]["accuracy_all"], 0.5)
        self.assertAlmostEqual(by_label["k8"]["accuracy_all"], 1.0)
        self.assertAlmostEqual(by_label["k8"]["delta_vs_baseline"], 0.5)
        self.assertAlmostEqual(
            by_label["k8"]["by_question_type"]["B"]["delta_accuracy_all"], 1.0)
        self.assertIn("no significance", report["inference"])

    def test_duplicate_ids_are_rejected(self):
        k4 = self.root / "dup.jsonl"
        rows = study_records(4)
        rows.append(dict(rows[1]))
        write_jsonl(k4, rows)
        k8 = self.root / "k8.jsonl"
        write_jsonl(k8, study_records(8, corrects=(True, True)))
        with self.assertRaisesRegex((ValueError, self.tool.StudyAnalysisError),
                                    "duplicate"):
            self.tool.compare_runs([("k4", k4), ("k8", k8)])

    def test_different_question_sets_are_rejected(self):
        k4 = self.root / "k4.jsonl"
        k8 = self.root / "k8.jsonl"
        write_jsonl(k4, study_records(4))
        other = study_records(8, corrects=(True, True))
        other[1]["question"] = "changed question?"
        write_jsonl(k8, other)
        with self.assertRaisesRegex(self.tool.StudyAnalysisError, "not comparable|different"):
            self.tool.compare_runs([("k4", k4), ("k8", k8)])

    def test_mixed_strategy_is_rejected(self):
        k4 = self.root / "k4.jsonl"
        k8 = self.root / "k8.jsonl"
        write_jsonl(k4, study_records(4))
        write_jsonl(k8, study_records(8, strategy="decompose", corrects=(True, True)))
        with self.assertRaisesRegex(self.tool.StudyAnalysisError, "strategy|protocol"):
            self.tool.compare_runs([("k4", k4), ("k8", k8)])

    def test_trace_exports_real_records_only(self):
        _, k8 = self._runs()[1]
        out = self.root / "trace.jsonl"
        report = self.tool.export_trace(k8, out)
        self.assertEqual(report["n_records"], 2)
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual(rows[0]["sample_idx"], 0)
        self.assertEqual(rows[0]["question"], "question 0?")
        self.assertEqual(rows[0]["k"], 8)
        self.assertNotIn("raw", rows[0])  # only copied real fields

    def test_cli_compare_runs_model_free(self):
        runs = self._runs()
        out = self.root / "compare.json"
        cmd = [sys.executable, str(ROOT / "tools" / "analyze_studies.py"), "compare"]
        for label, path in runs:
            cmd += ["--run", f"{label}={path}"]
        cmd += ["--json-out", str(out)]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(cmd, cwd=ROOT, env=env, text=True,
                              capture_output=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("evidence-volume comparison", proc.stdout)
        payload = json.loads(out.read_text())
        self.assertTrue(payload["comparable"])


def mainline_records(
    corrects: tuple[bool, ...],
    *,
    types: tuple[str, ...] = ("Action", "Action", "Counting"),
    gold: str = "a",
    question_prefix: str = "question",
) -> list[dict]:
    """Mainline-style rows (no study_protocol/k fields)."""
    rows = [{"record_type": "header", "benchmark": "synthetic", "pipeline": "reveal_27b"}]
    for i, (correct, qtype) in enumerate(zip(corrects, types)):
        rows.append({
            "video_id": "v1",
            "sample_idx": i,
            "question_type": qtype,
            "question": f"{question_prefix} {i}?",
            "candidates": ["a", "b"],
            "gold_answer": gold,
            "pred_letter": "A" if correct else "B",
            "pred_text": "a" if correct else "b",
            "correct": correct,
            "error": None,
            "elapsed": 1.0,
            "trace_iters": [],
        })
    return rows


class PairedAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tool = load_tool("analyze_studies")

    def _pair(self) -> tuple[Path, Path]:
        before = self.root / "before.jsonl"
        after = self.root / "after.jsonl"
        write_jsonl(before, mainline_records((True, False, False)))
        write_jsonl(after, mainline_records((True, True, True)))
        return before, after

    def test_paired_overall_and_per_type_percentage_points(self):
        before, after = self._pair()
        report = self.tool.compare_paired(before, after)
        self.assertEqual(report["kind"], "paired_before_after_existing_runs")
        self.assertEqual(report["n_questions"], 3)
        overall = report["overall"]
        self.assertAlmostEqual(overall["before_accuracy_all"], 1 / 3)
        self.assertAlmostEqual(overall["after_accuracy_all"], 1.0)
        self.assertAlmostEqual(overall["delta_pp"], 200 / 3, places=6)
        self.assertAlmostEqual(
            report["by_question_type"]["Action"]["before_accuracy_all"], 0.5)
        self.assertAlmostEqual(
            report["by_question_type"]["Action"]["after_accuracy_all"], 1.0)
        self.assertAlmostEqual(
            report["by_question_type"]["Action"]["delta_pp"], 50.0)
        self.assertAlmostEqual(
            report["by_question_type"]["Counting"]["delta_pp"], 100.0)
        self.assertEqual(report["gold_comparison"]["both_present"], 3)
        self.assertIn("no significance", report["inference"])

    def test_paired_rejects_different_question_sets(self):
        before = self.root / "before.jsonl"
        after = self.root / "after.jsonl"
        write_jsonl(before, mainline_records((True, False, True)))
        write_jsonl(after, mainline_records((True, True)))
        with self.assertRaisesRegex(self.tool.StudyAnalysisError,
                                    "different question-ID sets"):
            self.tool.compare_paired(before, after)

    def test_paired_rejects_question_or_option_mismatch(self):
        before, after = self._pair()
        rows = mainline_records((True, True, True))
        rows[1]["question"] = "changed question?"
        write_jsonl(after, rows)
        with self.assertRaisesRegex(self.tool.StudyAnalysisError,
                                    "question/options content differs"):
            self.tool.compare_paired(before, after)

    def test_paired_rejects_gold_mismatch(self):
        before, after = self._pair()
        rows = mainline_records((True, True, True), gold="b")
        write_jsonl(after, rows)
        with self.assertRaisesRegex(self.tool.StudyAnalysisError,
                                    "gold answer differs"):
            self.tool.compare_paired(before, after)

    def test_paired_rejects_type_mismatch(self):
        before, after = self._pair()
        rows = mainline_records((True, True, True), types=("Action", "Counting", "Counting"))
        write_jsonl(after, rows)
        with self.assertRaisesRegex(self.tool.StudyAnalysisError,
                                    "question_type differs"):
            self.tool.compare_paired(before, after)

    def test_paired_uses_analyze_results_correctness_when_bool_missing(self):
        before, after = self._pair()
        rows = mainline_records((True, True, True))
        for row in rows[1:]:
            row.pop("correct")
        write_jsonl(after, rows)
        report = self.tool.compare_paired(before, after)
        self.assertAlmostEqual(report["overall"]["after_accuracy_all"], 1.0)

    def test_paired_cli_model_free(self):
        before, after = self._pair()
        out = self.root / "paired.json"
        cmd = [sys.executable, str(ROOT / "tools" / "analyze_studies.py"), "paired",
               "--before", str(before), "--after", str(after), "--json-out", str(out)]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(cmd, cwd=ROOT, env=env, text=True,
                              capture_output=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("paired before/after", proc.stdout)
        payload = json.loads(out.read_text())
        self.assertEqual(payload["n_questions"], 3)
        self.assertAlmostEqual(payload["overall"]["delta_pp"], 200 / 3, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
