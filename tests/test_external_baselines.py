"""Model-free tests for the external-baseline preflight.

Stdlib unittest only: no network, no pytest dependency, no third-party checkout
execution and no model load. Temporary fixtures use tempfile.TemporaryDirectory.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest import mock

import yaml

from tools import check_external_baselines as checker

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "configs" / "baselines" / "sources.yaml"
PROTOCOL = ROOT / "configs" / "baselines" / "protocol.yaml"


def identity(index: int) -> str:
    return hashlib.sha256(f"identity-{index}".encode()).hexdigest()


def manifest(benchmark: str = "lvbench", questions: int = 1267, videos: int = 86,
             salt: str = "a", records: bool = True) -> dict:
    data = {
        "schema_version": 1,
        "benchmark": benchmark,
        "loaded_questions": questions,
        "loaded_unique_videos_or_people": videos,
        "loaded_questions_manifest_sha256": hashlib.sha256(f"{benchmark}-{salt}".encode()).hexdigest(),
        "missing_loaded_video_ids": [],
    }
    if records:
        data["records"] = [
            {
                "sample_idx": i,
                "video_id": f"v{i % videos}",
                "question_identity_sha256": identity(i if salt == "a" else i + 10000),
            }
            for i in range(questions)
        ]
    return data


class ExternalBaselineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write_json(self, name: str, payload: dict) -> Path:
        path = self.tmp / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def write_env(self, name: str = "env.json", **overrides) -> Path:
        payload = {
            "schema_version": 1,
            "purpose": "test",
            "python": "3.11.9",
            "package_versions": {
                "transformers": "4.57.0",
                "qwen-vl-utils": "0.0.14",
                "vllm": "0.11.0",
            },
            "ffmpeg_version_line": "ffmpeg version test",
        }
        payload.update(overrides)
        return self.write_json(name, payload)

    def run_cli(self, args: list[str]):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = checker.main(args)
        stdout = out.getvalue()
        stderr = err.getvalue()
        payload = json.loads(stdout) if stdout.strip() else None
        return code, payload, stdout, stderr

    def common_args(self, method: str, mf: Path, **kwargs) -> list[str]:
        args = [
            "--method", method,
            "--manifest", str(mf),
            "--sources", str(SOURCES),
            "--protocol", str(PROTOCOL),
        ]
        for option, value in kwargs.items():
            args.extend([f"--{option.replace('_', '-')}", value])
        return args

    def test_help_is_model_free(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as exc:
                checker.main(["--help"])
        self.assertEqual(exc.exception.code, 0)
        text = out.getvalue()
        self.assertIn("--checkout", text)
        self.assertIn("network", text)
        self.assertIn("clone", text)
        self.assertIn("install", text)

    def test_reviewed_config_is_consistent_and_does_not_guess_urls(self):
        sources = yaml.safe_load(SOURCES.read_text())
        protocol = yaml.safe_load(PROTOCOL.read_text())
        self.assertEqual(set(protocol["methods"]), set(sources["sources"]))
        for method_id, method in protocol["methods"].items():
            self.assertIn(method["source_id"], sources["sources"])
            self.assertNotIn("reported", method)
            source = sources["sources"][method["source_id"]]
            commands = checker.commands_for(source)
            if not (source.get("dependencies") or {}).get("install_verified"):
                self.assertEqual(commands["install_commands"], [])
            if not (source.get("run") or {}).get("run_verified"):
                self.assertEqual(commands["run_commands"], [])

        self.assertEqual(sources["sources"]["video_rag"]["paper"]["arxiv"], "2411.13093")
        self.assertEqual(sources["sources"]["video_rts"]["paper"]["arxiv"], "2507.06485")
        self.assertEqual(
            sources["sources"]["video_rts"]["official"]["repo"],
            "https://github.com/Ziyang412/Video-RTS",
        )
        self.assertIn("Qwen3.5-27B", sources["sources"]["qwen3_5_standalone"]["display_name"])
        self.assertIsNone(sources["sources"]["gemini_2_5_pro"]["official"]["repo"])
        self.assertFalse(sources["sources"]["gemini_2_5_pro"]["official"]["verified"])
        self.assertFalse(sources["sources"]["qwen3_5_standalone"]["run"]["run_verified"])
        for name in ("qwen3_vl", "qwen3_5_standalone", "gemini_2_5_pro", "gpt_5"):
            self.assertEqual(
                protocol["methods"][name]["adapter_status"],
                "missing_standalone_video_input_adapter",
            )
            self.assertTrue(protocol["methods"][name]["adapter_blocking"])

    def test_direct_qwen3vl_is_blocked_by_missing_standalone_video_adapter(self):
        mf = self.write_json("lvbench.json", manifest())
        env = self.write_env()
        code, report, _, _ = self.run_cli(self.common_args(
            "qwen3_vl", mf, env=f"qwen3_vl={env}", model="qwen3_vl=Qwen/Qwen3-VL-32B-Instruct"
        ))
        method = report["methods"]["qwen3_vl"]
        self.assertEqual(code, 1)
        self.assertFalse(method["runnable"])
        self.assertIn("missing_standalone_video_input_adapter", method["blockers"])
        self.assertEqual(method["manifest_compatibility"]["status"], "count_compatible_identity_unverified")
        self.assertTrue(method["commands"]["install_verified"])
        self.assertFalse(method["commands"]["executed"])
        self.assertIsNone(method["commands"]["paper_specific_command"])

    def test_manifest_count_mismatch_blocks_subset(self):
        mf = self.write_json("subset.json", manifest(questions=100, videos=10))
        env = self.write_env()
        code, report, _, _ = self.run_cli(self.common_args(
            "qwen3_vl", mf, env=f"qwen3_vl={env}", model="qwen3_vl=Qwen3-VL-32B"
        ))
        method = report["methods"]["qwen3_vl"]
        self.assertEqual(code, 1)
        self.assertIn("manifest_question_count_mismatch", method["blockers"])
        self.assertIn("manifest_video_count_mismatch", method["blockers"])
        self.assertFalse(method["runnable"])

    def test_modular_vgent_is_blocked_by_missing_adapter_and_task_adapter(self):
        checkout = self.tmp / "vgent"
        checkout.mkdir()
        (checkout / "README.md").write_text("fixture", encoding="utf-8")
        (checkout / "requirements.txt").write_text("fixture", encoding="utf-8")
        mf = self.write_json("lvbench.json", manifest())
        env = self.write_env()
        code, report, _, _ = self.run_cli(self.common_args(
            "vgent", mf, checkout=f"vgent={checkout}", env=f"vgent={env}",
            model="vgent=Qwen3.5-27B",
        ))
        method = report["methods"]["vgent"]
        self.assertEqual(code, 1)
        self.assertIn("missing_qwen3_5_loader_and_task_adapters", method["blockers"])
        self.assertIn("manifest_benchmark_unsupported_by_official_adapter", method["blockers"])
        self.assertTrue(method["adapter"]["blocking"])

    def test_m3_agent_requires_released_checkpoint_warning(self):
        checkout = self.tmp / "m3"
        checkout.mkdir()
        for rel in ("README.md", "setup.sh", "m3_agent/control.py",
                    "m3_agent/memorization_memory_graphs.py"):
            path = checkout / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture", encoding="utf-8")
        mf = self.write_json("videomme.json", manifest("videomme", 900, 300))
        env = self.write_env(package_versions={
            "qwen-omni-utils": "0.0.4", "vllm": "0.8.4", "numpy": "1.26.4"
        })
        code, report, _, _ = self.run_cli(self.common_args(
            "m3_agent", mf, checkout=f"m3_agent={checkout}", env=f"m3_agent={env}",
            model="m3_agent=M3-Agent-Control-32B",
        ))
        method = report["methods"]["m3_agent"]
        self.assertEqual(code, 1)
        self.assertIn("released_checkpoint_must_be_confirmed_by_user", method["warnings"])
        self.assertIn("released_checkpoint_only_and_missing_manifest_adapter", method["blockers"])

    def test_reference_manifest_identity_mismatch(self):
        current = self.write_json("current.json", manifest(salt="a"))
        reference = self.write_json("reference.json", manifest(salt="b"))
        env = self.write_env()
        code, report, _, _ = self.run_cli(self.common_args(
            "qwen3_vl", current, reference_manifest=str(reference),
            env=f"qwen3_vl={env}", model="qwen3_vl=Qwen3-VL-32B",
        ))
        method = report["methods"]["qwen3_vl"]
        self.assertEqual(code, 1)
        self.assertFalse(report["reference_manifest"]["match"])
        self.assertIn("reference_manifest_mismatch", method["blockers"])
        self.assertTrue(
            {"digest", "records_identity_digest"}
            & set(report["reference_manifest"]["mismatches"])
        )

    def test_credentials_are_presence_only_and_never_printed(self):
        secret = "fixture-secret-value-not-a-key"
        mf = self.write_json("lvbench.json", manifest())
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": secret}):
            code, report, stdout, stderr = self.run_cli(self.common_args(
                "gpt_5", mf, model="gpt_5=gpt-5",
            ))
        method = report["methods"]["gpt_5"]
        self.assertEqual(code, 1)
        self.assertFalse(method["runnable"])
        self.assertIn("missing_standalone_video_input_adapter", method["blockers"])
        self.assertEqual(method["credentials"]["env_vars_present"], ["OPENAI_API_KEY"])
        self.assertNotIn(secret, stdout)
        self.assertNotIn(secret, stderr)
        self.assertFalse(method["credentials"]["secret_values_reported"])

    def test_missing_credential_config_is_a_blocker_without_secret_values(self):
        mf = self.write_json("lvbench.json", manifest())
        with mock.patch.dict(os.environ, {}, clear=True):
            code, report, stdout, _ = self.run_cli(self.common_args(
                "gpt_5", mf, model="gpt_5=gpt-5",
            ))
        method = report["methods"]["gpt_5"]
        self.assertEqual(code, 1)
        self.assertIn("missing_credential_config", method["blockers"])
        self.assertEqual(method["credentials"]["env_vars_missing"], ["OPENAI_API_KEY"])
        self.assertNotIn("fixture-secret", stdout)

    def test_api_config_file_is_checked_by_existence_not_content(self):
        secret = "fixture-config-secret-not-a-key"
        config = self.tmp / "api.txt"
        config.write_text(secret, encoding="utf-8")
        mf = self.write_json("lvbench.json", manifest())
        code, report, stdout, _ = self.run_cli(self.common_args(
            "gpt_5", mf, model="gpt_5=gpt-5", api_config=f"gpt_5={config}",
        ))
        method = report["methods"]["gpt_5"]
        self.assertEqual(code, 1)
        self.assertTrue(method["credentials"]["api_config_present"])
        self.assertIn("missing_standalone_video_input_adapter", method["blockers"])
        self.assertNotIn(secret, stdout)

    def test_no_network_socket_is_touched(self):
        mf = self.write_json("lvbench.json", manifest())
        env = self.write_env()

        def boom(*args, **kwargs):
            raise AssertionError("network must not be used")

        with mock.patch.object(socket, "socket", side_effect=boom):
            code, report, _, _ = self.run_cli(self.common_args(
                "qwen3_vl", mf, env=f"qwen3_vl={env}", model="qwen3_vl=Qwen3-VL-32B",
            ))
        self.assertEqual(code, 1)
        self.assertFalse(report["policy"]["network"])
        self.assertIn("missing_standalone_video_input_adapter",
                      report["methods"]["qwen3_vl"]["blockers"])

    def test_unverified_qwen35_has_no_guessed_run_command(self):
        mf = self.write_json("lvbench.json", manifest())
        code, report, _, _ = self.run_cli(self.common_args(
            "qwen3_5_standalone", mf, model="qwen3_5_standalone=Qwen/Qwen3.5-27B",
        ))
        method = report["methods"]["qwen3_5_standalone"]
        self.assertEqual(code, 1)
        self.assertIn("missing_standalone_video_input_adapter", method["blockers"])
        self.assertEqual(method["commands"]["run_commands"], [])
        self.assertIsNone(method["commands"]["paper_specific_command"])
        self.assertIn("official_run_commands_unverified", method["warnings"])

    def test_capture_environment_package_versions_format(self):
        path = self.write_json("capture.json", {
            "schema_version": 1,
            "python": "3.11.9",
            "package_versions": {
                "transformers": "4.57.0",
                "qwen-vl-utils": "0.0.14",
                "vllm": "0.11.0",
            },
            "ffmpeg_version_line": "ffmpeg version 6.1",
        })
        env = checker.read_environment(path)
        self.assertEqual(env["python"], "3.11.9")
        self.assertEqual(env["packages"]["qwen-vl-utils"], "0.0.14")
        self.assertTrue(env["executables"]["ffmpeg"])

    def test_unknown_method_exits_2(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = checker.main(["--method", "not_a_method"])
        self.assertEqual(code, 2)
        self.assertIn("unknown method", err.getvalue())

    def test_manifest_duplicate_sample_idx_is_error(self):
        data = manifest(questions=3, videos=1)
        data["records"][1]["sample_idx"] = 0
        mf = self.write_json("dupes.json", data)
        env = self.write_env()
        code, report, _, _ = self.run_cli(self.common_args(
            "qwen3_vl", mf, model="qwen3_vl=Qwen3-VL-32B", env=f"qwen3_vl={env}",
        ))
        self.assertEqual(code, 1)
        self.assertIn("manifest_duplicate_sample_idx", report["manifest"]["blockers"])


if __name__ == "__main__":
    unittest.main()
