"""Model-free tests for the new experiment entrypoints and retrieval-budget knobs.

Scope: direct-sufficiency diagnostic wiring, verifier/rubric injection in the
loop, retrieval-budget resolution/forwarding, and CLI/shell help surfaces. No
model, network, GPU, dataset or private credential is used.
"""
from __future__ import annotations

import inspect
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

import experiments.core.reveal as reveal_loop  # noqa: E402
import experiments.reveal_27b as reveal_cli  # noqa: E402
from experiments.ablations import _entrypoint as ablation_entrypoint  # noqa: E402
from experiments.ablations import _pipeline as ablation_pipeline  # noqa: E402
from experiments.direct_sufficiency import (  # noqa: E402
    DEFAULT_OUT_NAME,
    DIRECT_NO_RUBRIC_SENTINEL,
    DirectSufficiencyPipelineVerifier,
    make_direct_pipeline,
)
from experiments.reveal_27b import (  # noqa: E402
    _build_arg_parser,
    resolve_retrieval_budget,
    route_pipeline_budget_kwargs,
)
from experiments.verifier_sources import (  # noqa: E402
    DIRECT_SUFFICIENCY_PROMPT,
    DirectSufficiencyVerifier,
)


class FakeLLM:
    def __init__(self, response=None):
        self.response = json.dumps(
            response if response is not None
            else {"sufficient": True, "missing_evidence_analysis": ""}
        )
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.response


class FakeBank:
    """Minimal MemoryBank-shaped object for the loop (no files, no vectors)."""

    def __init__(self, n=4):
        self.chunks = [
            SimpleNamespace(
                chunk_id=i,
                memory_text=f"chunk {i}",
                v_text=[1.0, 0.0],
                start_time=float(i),
                end_time=float(i + 1),
                asr="",
            )
            for i in range(n)
        ]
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
        self.calls.append((question, candidates, list(evidence), kwargs))
        return {"answer": "A", "raw": "A"}


class FakePlanner:
    def __init__(self, llm):
        self.llm = llm

    def decompose_iter0(self, question, candidates):
        return {"think": "test", "strategy": "query", "queries": [question],
                "reasoning": "test"}


class VerifierStub:
    def __init__(self, label="SUFFICIENT"):
        self.label = label
        self.calls = []

    def verify(self, question, candidates, evidence_texts, rubric, keyframe_images=()):
        self.calls.append({
            "question": question,
            "candidates": list(candidates),
            "evidence": list(evidence_texts),
            "rubric": rubric,
            "keyframes": list(keyframe_images),
        })
        return {
            "label": self.label,
            "rubric_criteria_scores": {},
            "rubric_score": 1.0 if self.label == "SUFFICIENT" else 0.0,
            "missing_evidence_analysis": None,
        }


class RecordingVerifier:
    instances = []

    def __init__(self, llm):
        self.llm = llm
        RecordingVerifier.instances.append(self)

    def verify(self, question, candidates, evidence_texts, rubric, keyframe_images=()):
        return {"label": "SUFFICIENT", "rubric_criteria_scores": {},
                "rubric_score": 1.0, "missing_evidence_analysis": None}


class DirectPipelineTests(unittest.TestCase):
    def test_adapter_accepts_and_ignores_rubric(self):
        llm = FakeLLM()
        adapter = DirectSufficiencyPipelineVerifier(llm)
        rubric = {"rubric_criteria": [{"name": "SECRET_RUBRIC_ONLY"}]}
        result = adapter.verify("q?", ["one", "two"], ["ev"], rubric=rubric)
        self.assertEqual(result["label"], "SUFFICIENT")
        self.assertFalse(result["rubric_used"])
        self.assertEqual(result["verifier_source"], DirectSufficiencyVerifier.source)
        messages = llm.calls[0][0]
        self.assertEqual(messages[0]["content"], DIRECT_SUFFICIENCY_PROMPT)
        self.assertNotIn("SECRET_RUBRIC_ONLY", json.dumps(messages))

    def test_pipeline_injects_direct_verifier_and_rubric_sentinel(self):
        captured = {}

        def fake_run_reveal(question, candidates, bank, embedder, answerer, llm, **kwargs):
            captured.update(kwargs)
            captured["positional"] = (question, candidates, bank, embedder, answerer, llm)
            return {"answer": "A"}

        main_llm = FakeLLM()
        verifier_llm = FakeLLM()
        pipeline = make_direct_pipeline(fake_run_reveal)
        out = pipeline(
            "q", ["a"], object(), object(), object(), main_llm,
            verifier_llm=verifier_llm, task_type="t", final_top_k=4,
        )
        self.assertEqual(out, {"answer": "A"})
        self.assertIsInstance(captured["verifier"], DirectSufficiencyPipelineVerifier)
        self.assertIs(captured["verifier"]._direct.llm, verifier_llm)
        self.assertIs(captured["rubric"], DIRECT_NO_RUBRIC_SENTINEL)
        self.assertNotIn("verifier_llm", captured)
        self.assertEqual(captured["final_top_k"], 4)

    def test_real_direct_pipeline_runs_loop_without_loading_rubric(self):
        llm = FakeLLM({"sufficient": True, "missing_evidence_analysis": ""})

        def exploding_rubric(*args, **kwargs):
            raise AssertionError("direct pipeline must not load the runtime rubric")

        def fake_retrieve(*args, **kwargs):
            return (["[0s-1s] chunk 0"], [0], [[1.0, 0.0]])

        with mock.patch.object(reveal_loop, "Planner", FakePlanner), \
             mock.patch.object(reveal_loop, "get_rubric_dict", exploding_rubric), \
             mock.patch.object(reveal_loop, "_multi_pool_retrieve", fake_retrieve):
            pipeline = make_direct_pipeline()
            result = pipeline(
                "Q?", ["a", "b"], FakeBank(), FakeEmbedder(), FakeAnswerer(), llm,
                task_type="test_type", max_iter=1, keyframe_dir=None,
                rubric_rerank=False, final_top_k=2,
            )

        self.assertEqual(result["answer"], "A")
        self.assertEqual(result["trace_iters"][0]["verdict"], "SUFFICIENT")
        prompt_calls = [m for m, _ in llm.calls if m[0]["content"] == DIRECT_SUFFICIENCY_PROMPT]
        self.assertEqual(len(prompt_calls), 1)

    def test_direct_default_out_name_does_not_collide_with_mainline(self):
        self.assertEqual(DEFAULT_OUT_NAME, "direct_sufficiency.jsonl")
        self.assertNotEqual(DEFAULT_OUT_NAME, "reveal_27b.jsonl")


class LoopInjectionTests(unittest.TestCase):
    def _run(self, **overrides):
        bank = FakeBank()
        answerer = FakeAnswerer()
        kwargs = dict(
            question="Q?",
            candidates=["a", "b"],
            bank=bank,
            embedder=FakeEmbedder(),
            answerer=answerer,
            llm=object(),
            task_type="test_type",
            max_iter=1,
            keyframe_dir=None,
            rubric_rerank=False,
        )
        kwargs.update(overrides)
        return reveal_loop.run_reveal(**kwargs), answerer

    def test_injected_verifier_used_and_no_rubric_loaded(self):
        verifier = VerifierStub("SUFFICIENT")
        retrieve_calls = []

        def fake_retrieve(query, bank, embedder, coarse_top_k, final_top_k,
                          exclude_ids, max_time=None, **caps):
            retrieve_calls.append({
                "query": query, "coarse_top_k": coarse_top_k,
                "final_top_k": final_top_k, "caps": caps,
            })
            return (["[0s-1s] chunk 0"], [0], [[1.0, 0.0]])

        def exploding_rubric(*args, **kwargs):
            raise AssertionError("runtime rubric must not be loaded for an injected rubric")

        class ExplodingVerifier:
            def __init__(self, *args, **kwargs):
                raise AssertionError("default Verifier must not be constructed when injected")

        with mock.patch.object(reveal_loop, "Planner", FakePlanner), \
             mock.patch.object(reveal_loop, "Verifier", ExplodingVerifier), \
             mock.patch.object(reveal_loop, "get_rubric_dict", exploding_rubric), \
             mock.patch.object(reveal_loop, "_multi_pool_retrieve", fake_retrieve):
            result, answerer = self._run(
                verifier=verifier,
                rubric=DIRECT_NO_RUBRIC_SENTINEL,
                final_top_k=3,
                coarse_top_k=5,
                l1_pool_cap=9,
                l2_cap=3,
                l3_cap=1,
            )

        self.assertEqual(result["trace_iters"][0]["verdict"], "SUFFICIENT")
        self.assertEqual(len(verifier.calls), 1)
        self.assertIs(verifier.calls[0]["rubric"], DIRECT_NO_RUBRIC_SENTINEL)
        self.assertEqual(verifier.calls[0]["evidence"], ["[0s-1s] chunk 0"])
        self.assertEqual(retrieve_calls[0]["final_top_k"], 3)
        self.assertEqual(retrieve_calls[0]["coarse_top_k"], 5)
        self.assertEqual(retrieve_calls[0]["caps"],
                         {"l1_pool_cap": 9, "l2_cap": 3, "l3_cap": 1})
        self.assertEqual(len(answerer.calls), 1)

    def test_defaults_construct_verifier_and_load_rubric(self):
        RecordingVerifier.instances = []
        rubric_calls = []
        sentinel_rubric = {"rubric_criteria": [], "sufficient_threshold": 0.7}

        def fake_get_rubric(question, task_type=None):
            rubric_calls.append((question, task_type))
            return sentinel_rubric

        def fake_retrieve(*args, **kwargs):
            return (["[0s-1s] chunk 0"], [0], [[1.0, 0.0]])

        with mock.patch.object(reveal_loop, "Planner", FakePlanner), \
             mock.patch.object(reveal_loop, "Verifier", RecordingVerifier), \
             mock.patch.object(reveal_loop, "get_rubric_dict", fake_get_rubric), \
             mock.patch.object(reveal_loop, "_multi_pool_retrieve", fake_retrieve):
            result, _ = self._run()

        self.assertEqual(len(RecordingVerifier.instances), 1)
        self.assertEqual(rubric_calls, [("Q?", "test_type")])
        self.assertEqual(result["trace_iters"][0]["verdict"], "SUFFICIENT")


class RetrievalBudgetTests(unittest.TestCase):
    def test_defaults_match_paper_mainline(self):
        self.assertEqual(resolve_retrieval_budget(), {
            "final_top_k": 8,
            "coarse_top_k": 8,
            "l1_pool_cap": 8,
            "l2_cap": 4,
            "l3_cap": 2,
        })

    def test_budget_resolution_and_validation(self):
        budget = resolve_retrieval_budget(final_top_k=4)
        self.assertEqual(budget["final_top_k"], 4)
        self.assertEqual(budget["coarse_top_k"], 8)
        self.assertEqual(resolve_retrieval_budget(final_top_k=12)["coarse_top_k"], 12)
        budget = resolve_retrieval_budget(
            final_top_k=6, coarse_top_k=7, l1_pool_cap=10, l2_cap=2, l3_cap=1)
        self.assertEqual(budget, {
            "final_top_k": 6, "coarse_top_k": 7, "l1_pool_cap": 10,
            "l2_cap": 2, "l3_cap": 1,
        })
        for bad in (0, -3, "abc"):
            with self.assertRaises(ValueError):
                resolve_retrieval_budget(final_top_k=bad)

    def test_cli_defaults_and_flags(self):
        args = _build_arg_parser().parse_args(["--config", "x.yaml"])
        self.assertIsNone(args.final_top_k)
        self.assertIsNone(args.coarse_top_k)
        self.assertFalse(args.no_rubric_rerank)

        args = _build_arg_parser().parse_args([
            "--config", "x.yaml", "--final-top-k", "4", "--coarse-top-k", "6",
            "--l1-pool-cap", "9", "--l2-cap", "3", "--l3-cap", "1",
            "--no-rubric-rerank",
        ])
        self.assertEqual(args.final_top_k, 4)
        self.assertEqual(args.coarse_top_k, 6)
        self.assertEqual((args.l1_pool_cap, args.l2_cap, args.l3_cap), (9, 3, 1))
        self.assertTrue(args.no_rubric_rerank)


class HarnessPipelineCompatibilityTests(unittest.TestCase):
    """The shared 27b harness must not send layer caps to the ablation pipeline."""

    def setUp(self):
        self.budget = resolve_retrieval_budget()

    def _bind(self, pipeline, kwargs):
        inspect.signature(pipeline).bind(
            question="q", candidates=["a"], bank=None, embedder=None,
            answerer=None, llm=None, **kwargs,
        )

    def test_ablation_pipeline_accepts_routed_harness_budget(self):
        routed = route_pipeline_budget_kwargs(ablation_pipeline.run_reveal, self.budget)
        self.assertEqual(routed, {"final_top_k": 8, "coarse_top_k": 8})
        self._bind(ablation_pipeline.run_reveal, routed)

    def test_ablation_pipeline_honours_layer_env_not_budget_flags(self):
        overrides = ablation_entrypoint.ablation_metadata_overrides({
            "REVEAL_MP_L1_CAP": "8",
            "REVEAL_MP_L2_CAP": "0",
            "REVEAL_MP_L3_CAP": "0",
        })
        self.assertEqual(
            (overrides["l1_pool_cap"], overrides["l2_cap"], overrides["l3_cap"]),
            (8, 0, 0),
        )
        self.assertFalse(overrides["rubric_used"])
        self.assertFalse(overrides["rubric_rerank"])

    def test_explicit_layer_cap_rejected_for_ablation(self):
        with self.assertRaisesRegex(ValueError, "REVEAL_MP_L1_CAP"):
            route_pipeline_budget_kwargs(
                ablation_pipeline.run_reveal, self.budget,
                requested={"l1_pool_cap": True},
            )

    def test_core_and_direct_pipelines_receive_all_budget_knobs(self):
        for pipeline in (reveal_loop.run_reveal, make_direct_pipeline()):
            routed = route_pipeline_budget_kwargs(pipeline, self.budget)
            self.assertEqual(set(routed), set(reveal_cli._BUDGET_FIELDS))
            self._bind(pipeline, routed)

    def test_run_arm_marks_rubric_unused_in_metadata(self):
        env = {
            "REVEAL_UNIFIED_OFFLINE": "1",
            "REVEAL_MP_L1_CAP": "8",
            "REVEAL_MP_L2_CAP": "0",
            "REVEAL_MP_L3_CAP": "0",
        }
        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch.object(sys, "argv", ["iter.py", "--config", "x.yaml"]), \
             mock.patch.object(reveal_cli, "main") as fake_main:
            ablation_entrypoint.run_arm(env, default_max_iter=3)
        self.assertIs(fake_main.call_args.kwargs["run_pipeline"], ablation_pipeline.run_reveal)
        overrides = fake_main.call_args.kwargs["metadata_overrides"]
        self.assertFalse(overrides["rubric_used"])
        self.assertFalse(overrides["rubric_rerank"])
        self.assertEqual((overrides["l1_pool_cap"], overrides["l2_cap"], overrides["l3_cap"]),
                         (8, 0, 0))

    def test_main_writes_rubric_unused_metadata_for_ablation_arm(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "benchmark": {"name": "fake"},
                "paths": {"outputs_root": str(root)},
                "eval": {"output_dir": str(root / "results")},
            }
            overrides = ablation_entrypoint.ablation_metadata_overrides({
                "REVEAL_MP_L1_CAP": "8",
                "REVEAL_MP_L2_CAP": "0",
                "REVEAL_MP_L3_CAP": "0",
            })

            def fake_pipeline(**kwargs):
                return {"answer": "A"}

            with mock.patch.object(reveal_cli, "load_config", return_value=cfg), \
                 mock.patch.object(reveal_cli, "load_samples",
                                   side_effect=RuntimeError("stop-after-metadata")), \
                 mock.patch.object(sys, "argv", ["test", "--config", "fake.yaml"]):
                with self.assertRaisesRegex(RuntimeError, "stop-after-metadata"):
                    reveal_cli.main(run_pipeline=fake_pipeline,
                                    metadata_overrides=overrides)

            meta = json.loads(
                (root / "results" / "meta" / "reveal_27b.meta.json").read_text()
            )
            self.assertFalse(meta["rubric_used"])
            self.assertIsNone(meta["rubric_path"])
            self.assertIsNone(meta["rubric_sha1"])
            self.assertFalse(meta["rubric_rerank"])
            self.assertEqual((meta["l1_pool_cap"], meta["l2_cap"], meta["l3_cap"]),
                             (8, 0, 0))


class HelpSurfaceTests(unittest.TestCase):
    def _run(self, cmd, timeout=90):
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return subprocess.run(
            cmd, cwd=ROOT, env=env, capture_output=True, text=True,
            timeout=timeout, check=False,
        )

    def test_mainline_cli_help_lists_budget_flags(self):
        proc = self._run([sys.executable, "experiments/reveal_27b.py", "--help"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in ("--final-top-k", "--coarse-top-k", "--l1-pool-cap",
                     "--l2-cap", "--l3-cap", "--no-rubric-rerank"):
            self.assertIn(flag, proc.stdout)

    def test_direct_cli_help_runs_without_models(self):
        proc = self._run([sys.executable, "experiments/direct_sufficiency.py", "--help"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--final-top-k", proc.stdout)
        self.assertIn("--verifier-api-url", proc.stdout)

    def test_shell_help_surfaces_budget(self):
        for script in ("scripts/run_eval.sh", "scripts/run_eval_direct.sh"):
            proc = self._run(["bash", script, "--help"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("FINAL_TOP_K", proc.stdout)
        proc = self._run(["bash", "scripts/run_eval_direct.sh", "--help"])
        self.assertIn("DIRECT_RERANK", proc.stdout)
        self.assertIn("Do not report this arm as REVEAL", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
