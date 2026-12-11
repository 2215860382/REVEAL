"""Root archive layout checks; no model, network or repository history needed."""
from __future__ import annotations
import ast
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def release_tool():
    spec = importlib.util.spec_from_file_location("release_layout", ROOT / "tools/prepare_code_release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PublicLayoutTests(unittest.TestCase):
    def test_archive_defaults_to_repository_root(self):
        tree = ast.parse((ROOT / "tools/prepare_code_release.py").read_text())
        call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument"
                    and n.args and isinstance(n.args[0], ast.Constant)
                    and n.args[0].value == "--out-dir")
        default = next(k.value for k in call.keywords if k.arg == "default")
        self.assertIsInstance(default, ast.Name)
        self.assertEqual(default.id, "ROOT")

    def test_payload_excludes_internal_data_and_its_own_archive(self):
        files = release_tool().collect()
        self.assertIn("outputs/rubric/rubric_library.yaml", files)
        self.assertIn("README.md", files)
        self.assertIn("scripts/run_eval_direct.sh", files)
        self.assertIn("experiments/direct_sufficiency.py", files)
        self.assertIn("docs/REPRODUCTION.md", files)
        self.assertIn("configs/studies/evidence_volume.yaml", files)
        self.assertIn("configs/studies/oracle_calibration.yaml", files)
        self.assertIn("configs/baselines/sources.yaml", files)
        self.assertIn("tools/development_workflow.py", files)
        self.assertIn("tools/measure_run.py", files)
        self.assertIn("CAMERA_READY_CHECKLIST.md", files)
        self.assertNotIn("CODE_MANIFEST.json", files)
        self.assertTrue(all(not name.endswith((".zip", ".pdf")) for name in files))
        forbidden = ("camera_ready/", "final_materials/", "Overleaf/", ".git/", "outputs/memory/")
        self.assertTrue(all(not name.startswith(forbidden) for name in files))

    def test_public_markdown_is_consolidated(self):
        files = release_tool().collect()
        markdown = {name for name in files if name.endswith(".md")}
        self.assertEqual(markdown, {
            "README.md", "METHOD.md", "CAMERA_READY_CHECKLIST.md",
            "docs/REPRODUCTION.md", "docs/THIRD_PARTY_NOTICES.md",
        })
        self.assertNotIn("LICENSE_PENDING.md", files)
        self.assertNotIn("PROJECT_LAYOUT.md", files)

    def test_unified_requirements_keep_all_original_active_packages(self):
        import re
        lines = (ROOT / "requirements.txt").read_text().splitlines()
        active = [line.split("#", 1)[0].strip() for line in lines
                  if line.strip() and not line.lstrip().startswith("#")]
        names = [re.split(r"[<>=!~;\[\s]", line, 1)[0].lower() for line in active]
        expected = {
            "numpy", "pandas", "pyarrow", "pillow", "pyyaml", "pydantic",
            "requests", "aiohttp", "opencv-python", "torch", "torchvision",
            "transformers", "accelerate", "qwen-vl-utils", "huggingface_hub",
            "safetensors", "sentencepiece", "protobuf", "einops", "av",
            "fastapi", "httpx",
        }
        self.assertEqual(set(names), expected)
        self.assertEqual(len(names), len(set(names)), "duplicate dependency declarations")
        self.assertEqual(sorted(p.name for p in ROOT.glob("requirements*.txt")),
                         ["requirements.txt"])

    def test_requested_root_artifacts_are_not_ignored(self):
        lines = (ROOT / ".gitignore").read_text().splitlines()
        self.assertIn("!/REVEAL_code.zip", lines)
        self.assertIn("*.zip", lines)
        self.assertIn("*.pdf", lines)
        self.assertFalse(any(line.startswith("!/") and line != "!/REVEAL_code.zip"
                             and line.endswith((".pdf", ".zip")) for line in lines))
        self.assertIn(".code_release_checks/", lines)


if __name__ == "__main__":
    unittest.main()
