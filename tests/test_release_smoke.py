"""Model-free smoke tests for the REVEAL source release preparation.

Scope
-----
These tests are deliberately static / CPU-only:

* every Python file under ``src/`` and ``experiments/`` parses as AST;
* local package imports resolve and package ``__init__`` exports are sensible;
* the paper-mainline rubric defaults (306 criteria, threshold 0.7, min
  aggregation) and grouping defaults (adjacent / 0.8 with explicit anchor mode)
  are preserved;
* answer parsing / accuracy helpers work without any model;
* source files do not contain absolute user-home paths or obvious secrets.

They do NOT load model weights, call APIs, exercise GPU code, or claim an
end-to-end run.  The CLI ``--help`` checks are included only because they are
lightweight; they must not require a local torch/vLLM installation.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("src", "experiments")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _code_files():
    """Yield all released Python source files (excluding caches)."""
    for base in CODE_DIRS:
        base_path = ROOT / base
        if not base_path.is_dir():
            continue
        for path in sorted(base_path.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            yield path


def _module_path(dotted: str) -> Path | None:
    """Resolve a dotted module name to a .py file or package __init__.py."""
    if not dotted:
        return None
    target = ROOT.joinpath(*dotted.split("."))
    py_file = target.with_suffix(".py")
    if py_file.is_file():
        return py_file
    init_file = target / "__init__.py"
    if init_file.is_file():
        return init_file
    return None


def _module_dotted_name(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _module_level_names(path: Path) -> set[str]:
    """Collect names bound at module level without descending into functions.

    This is enough to check that ``from x import name`` targets exist.  It also
    descends into module-level ``if`` / ``try`` / ``with`` / loop blocks, which
    are common for compatibility shims and optional imports.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()

    def visit(statements):
        for node in statements:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    _collect_target(target, names)
            elif isinstance(node, ast.AnnAssign):
                _collect_target(node.target, names)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    names.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        names.add(alias.asname or alias.name)
            elif isinstance(node, (ast.If, ast.Try)):
                visit(node.body)
                visit(node.orelse)
                for handler in getattr(node, "handlers", []):
                    visit(handler.body)
                visit(getattr(node, "finalbody", []))
            elif isinstance(node, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)):
                visit(node.body)

    visit(tree.body)
    return names


def _collect_target(target, names: set[str]) -> None:
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            _collect_target(element, names)


def _resolve_relative_import(module: str, level: int, imported: str | None) -> str:
    package_parts = module.split(".")[:-1]
    if level > 1:
        package_parts = package_parts[: -(level - 1)]
    if imported:
        package_parts = package_parts + imported.split(".")
    return ".".join(part for part in package_parts if part)


class CodeInventoryTests(unittest.TestCase):
    def test_all_release_code_parses(self):
        files = list(_code_files())
        self.assertGreater(len(files), 20, "release source tree looks unexpectedly empty")
        for path in files:
            with self.subTest(path=str(path.relative_to(ROOT))):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_local_imports_resolve(self):
        problems = []
        for path in _code_files():
            module = _module_dotted_name(path)
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        if root in CODE_DIRS and _module_path(alias.name) is None:
                            problems.append(f"{path.relative_to(ROOT)}:{node.lineno}: missing module {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        target = _resolve_relative_import(module, node.level, node.module)
                    else:
                        target = node.module or ""
                        if target.split(".")[0] not in CODE_DIRS:
                            continue
                    target_file = _module_path(target)
                    if target_file is None:
                        problems.append(f"{path.relative_to(ROOT)}:{node.lineno}: missing module {target}")
                        continue
                    known = _module_level_names(target_file)
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        if alias.name not in known and _module_path(f"{target}.{alias.name}") is None:
                            problems.append(
                                f"{path.relative_to(ROOT)}:{node.lineno}: "
                                f"{target} has no top-level name {alias.name}"
                            )
        self.assertEqual(problems, [], "\n".join(problems))

    def test_packages_have_inits_and_reasonable_exports(self):
        for base in CODE_DIRS:
            base_path = ROOT / base
            if not base_path.is_dir():
                continue
            for directory in sorted(p for p in base_path.rglob("*") if p.is_dir()):
                if "__pycache__" in directory.parts:
                    continue
                py_files = [f for f in directory.glob("*.py") if f.name != "__init__.py"]
                if not py_files:
                    continue  # data-only directory, e.g. src/dataloader/filters
                init_file = directory / "__init__.py"
                self.assertTrue(init_file.is_file(), f"missing {init_file.relative_to(ROOT)}")

                tree = ast.parse(init_file.read_text(encoding="utf-8"))
                for node in tree.body:
                    if isinstance(node, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
                    ):
                        exported = ast.literal_eval(node.value)
                        known = _module_level_names(init_file)
                        for name in exported:
                            available = name in known or (directory / f"{name}.py").is_file()
                            self.assertTrue(
                                available,
                                f"{init_file.relative_to(ROOT)} exports missing name {name}",
                            )

    def test_no_absolute_user_home_paths_or_obvious_secrets(self):
        # Report only file:line, never the matched text, so a real secret would
        # not be echoed by test output.
        home_pattern = re.compile(r"(/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|[A-Za-z]:\\\\Users\\\\)")
        secret_patterns = [
            re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
            re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
            re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
            re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
            re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}\b"),
            re.compile(
                r"(?i)\b(api[_-]?key|secret|token|password)\b\s*[:=]\s*['\"]([^'\"\s]{12,})['\"]"
            ),
        ]
        problems = []
        for path in _code_files():
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if home_pattern.search(line):
                    problems.append(f"{path.relative_to(ROOT)}:{lineno}: absolute user-home path")
                for pattern in secret_patterns:
                    if pattern.search(line):
                        problems.append(f"{path.relative_to(ROOT)}:{lineno}: possible secret literal")
                        break
        self.assertEqual(problems, [], "\n".join(problems))


class RubricTests(unittest.TestCase):
    def test_paper_mainline_rubric_306_and_threshold_07(self):
        rubric_file = ROOT / "outputs" / "rubric" / "rubric_library.yaml"
        if not rubric_file.is_file():
            self.skipTest("release package does not include outputs/rubric/rubric_library.yaml")
        try:
            import yaml
        except ImportError:
            self.skipTest("pyyaml is not installed")

        data = yaml.safe_load(rubric_file.read_text(encoding="utf-8")) or {}
        reserved = {"general", "types", "type_aliases", "templates", "keyword_rules"}
        general = data.get("general") or {}
        criteria = list(general.get("rubric_criteria") or [])
        for key, value in data.items():
            if key not in reserved and isinstance(value, dict) and value.get("rubric_criteria"):
                criteria.extend(value["rubric_criteria"])
        self.assertEqual(len(criteria), 306)
        self.assertAlmostEqual(float(general.get("sufficient_threshold")), 0.7)

    def test_verifier_loads_default_rubric(self):
        rubric_file = ROOT / "outputs" / "rubric" / "rubric_library.yaml"
        if not rubric_file.is_file():
            self.skipTest("release package does not include outputs/rubric/rubric_library.yaml")
        from src.agents.verifier import _rubric_config, get_rubric_dict

        old = os.environ.pop("REVEAL_RUBRIC_PATH", None)
        try:
            _rubric_config.cache_clear()
            rubric = get_rubric_dict("Which event is shown?")
            self.assertEqual(len(rubric["rubric_criteria"]), 306)
            self.assertAlmostEqual(float(rubric["sufficient_threshold"]), 0.7)
        finally:
            if old is None:
                os.environ.pop("REVEAL_RUBRIC_PATH", None)
            else:
                os.environ["REVEAL_RUBRIC_PATH"] = old
            _rubric_config.cache_clear()

    def test_min_over_options_is_default_aggregation(self):
        source = (ROOT / "src" / "agents" / "verifier.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        found = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr == "get"):
                continue
            args = node.args
            if (
                len(args) >= 2
                and isinstance(args[0], ast.Constant)
                and args[0].value == "REVEAL_SUFFICIENCY_AGG"
                and isinstance(args[1], ast.Constant)
                and args[1].value == "min"
            ):
                found = True
                break
        self.assertTrue(found, "verifier default sufficiency aggregation must be 'min'")

    def test_mainline_rubric_default_points_at_rubric_library(self):
        for rel in ("src/agents/verifier.py", "experiments/reveal_27b.py"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("rubric_library.yaml", text, f"{rel} should default to rubric_library.yaml")


class GroupingTests(unittest.TestCase):
    def test_grouping_defaults_and_explicit_anchor(self):
        try:
            import inspect
            import numpy as np
            from src.build_memory.core.frame_pipeline import (
                DEFAULT_GROUP_MODE,
                DEFAULT_GROUP_THETA,
                clean_and_group_frames,
                group_frames,
            )
        except ImportError as exc:
            self.skipTest(f"model-free grouping dependency unavailable: {exc}")

        self.assertEqual(DEFAULT_GROUP_THETA, 0.8)
        self.assertEqual(DEFAULT_GROUP_MODE, "adjacent")
        signature = inspect.signature(clean_and_group_frames).parameters
        self.assertEqual(signature["theta"].default, 0.8)
        self.assertEqual(signature["group_mode"].default, "adjacent")

        # Synthetic vectors at 0/25/50 degrees.  Adjacent cosine is high enough
        # to chain all three frames into one group; anchor comparison at 50° vs
        # 0° falls below 0.8 and must explicitly split.  This proves "anchor" is
        # an explicit opt-in rather than the paper default.
        angles = np.deg2rad([0.0, 25.0, 50.0])
        vectors = np.column_stack((np.cos(angles), np.sin(angles)))
        timestamps = [0.0, 1.0, 2.0]

        adjacent = group_frames(vectors, timestamps)
        anchor = group_frames(vectors, timestamps, theta=0.8, mode="anchor")
        self.assertEqual([g.frame_indices for g in adjacent], [[0, 1, 2]])
        self.assertEqual([g.frame_indices for g in anchor], [[0, 1], [2]])

        with self.assertRaises(ValueError):
            group_frames(vectors, timestamps, mode="not-a-mode")

    def test_cli_grouping_flags_use_shared_defaults(self):
        source = (ROOT / "src" / "build_memory" / "build_single_similarity.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(source)
        expected = {"--theta": "DEFAULT_GROUP_THETA", "--group-mode": "DEFAULT_GROUP_MODE"}
        seen = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr != "add_argument" or not node.args:
                continue
            flag = node.args[0]
            if not isinstance(flag, ast.Constant) or flag.value not in expected:
                continue
            default = next((k.value for k in node.keywords if k.arg == "default"), None)
            if isinstance(default, ast.Name):
                seen[flag.value] = default.id
        self.assertEqual(seen, expected)
        self.assertIn("group_mode=args.group_mode", source)


class EvalTests(unittest.TestCase):
    def test_parse_letter(self):
        from src.eval.parse_answer import candidate_text_for_letter, parse_letter

        self.assertEqual(parse_letter("B", 4), "B")
        self.assertEqual(parse_letter('{"answer": "C"}', 4), "C")
        self.assertEqual(parse_letter("The answer is D.", 4), "D")
        self.assertEqual(parse_letter("", 4), None)
        self.assertEqual(parse_letter("Z", 4), None)
        self.assertEqual(parse_letter("C", 2), None)
        self.assertEqual(candidate_text_for_letter("B", ["red", "blue", "green"]), "blue")
        self.assertEqual(candidate_text_for_letter("D", ["red", "blue"]), "")

    def test_compute_accuracy(self):
        from src.eval.compute_accuracy import compute_accuracy

        records = [
            {"question_type": "q1", "gold": "cat", "pred_letter": "A", "pred_text": "cat"},
            {"question_type": "q1", "gold": "dog", "pred_letter": None, "pred_text": ""},
            {"question_type": "q2", "gold": "red", "pred_letter": "B", "pred_text": "blue"},
            {"record_type": "metadata", "question_type": "q2", "gold": "red", "pred_text": "red"},
        ]
        result = compute_accuracy(records)
        self.assertEqual(result["q1"]["n"], 2)
        self.assertEqual(result["q1"]["correct"], 1)
        self.assertAlmostEqual(result["q1"]["accuracy"], 0.5)
        self.assertEqual(result["q1"]["no_letter"], 1)
        self.assertEqual(result["q2"]["n"], 1)
        self.assertEqual(result["q2"]["correct"], 0)
        self.assertEqual(result["__overall__"]["n"], 3)
        self.assertEqual(result["__overall__"]["correct"], 1)
        self.assertAlmostEqual(result["__overall__"]["accuracy"], 1 / 3)


class RequirementsTests(unittest.TestCase):
    IMPORT_TO_PACKAGE = {
        "numpy": "numpy",
        "pandas": "pandas",
        "PIL": "pillow",
        "yaml": "pyyaml",
        "pydantic": "pydantic",
        "requests": "requests",
        "aiohttp": "aiohttp",
        "cv2": "opencv-python",
        "torch": "torch",
        "transformers": "transformers",
        "vllm": "vllm",
        "qwen_vl_utils": "qwen-vl-utils",
        "FlagEmbedding": "flagembedding",
    }
    CORE_EXPECTED = {
        "numpy",
        "pandas",
        "pyarrow",
        "pillow",
        "pyyaml",
        "pydantic",
        "requests",
        "aiohttp",
        "opencv-python",
    }
    SERVING_EXPECTED = {"torch", "transformers", "qwen-vl-utils", "flagembedding", "vllm"}

    @staticmethod
    def _active_requirements(path: Path, include_commented: bool = False) -> set[str]:
        names = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            raw = line.strip()
            if not raw:
                continue
            if raw.startswith("#"):
                if not include_commented:
                    continue
                raw = raw.lstrip("#").strip()
                if not raw or raw.startswith("-"):
                    continue
            if raw.startswith("-"):
                continue
            token = raw.split("#", 1)[0].strip()
            token = re.split(r"[<>=!~;\[\s]", token, 1)[0].strip().lower()
            if token:
                names.add(token)
        return names

    def test_requirements_cover_release_imports(self):
        main = ROOT / "requirements.txt"
        self.assertTrue(main.is_file())
        self.assertEqual(sorted(p.name for p in ROOT.glob("requirements*.txt")),
                         ["requirements.txt"])
        active = self._active_requirements(main)
        self.assertTrue(self.CORE_EXPECTED.issubset(active), sorted(self.CORE_EXPECTED - active))
        # The author requested one list: model clients and test extras are now
        # active dependencies, while vLLM/local embedding backends stay optional.
        expected_model_and_test = {
            "torch", "torchvision", "transformers", "accelerate", "qwen-vl-utils",
            "huggingface_hub", "safetensors", "sentencepiece", "protobuf", "einops",
            "av", "fastapi", "httpx",
        }
        self.assertTrue(expected_model_and_test.issubset(active),
                        sorted(expected_model_and_test - active))
        self.assertNotIn("vllm", active)
        self.assertNotIn("flagembedding", active)
        self.assertNotIn("sentence-transformers", active)
        for name in self.SERVING_EXPECTED:
            self.assertIn(name, main.read_text().lower())

    def test_implicit_runtime_dependencies_are_declared(self):
        main_text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        # Keep a real v2 floor, not a fabricated exact historical pin.
        self.assertRegex(main_text, r"(?m)^pydantic\s*>=\s*2\.0\s*$")
        self.assertNotRegex(main_text, r"(?m)^pydantic\s*==")
        self.assertIn("pyarrow", self._active_requirements(ROOT / "requirements.txt"))

        schema = (ROOT / "src" / "build_memory" / "core" / "schema.py").read_text(encoding="utf-8")
        self.assertIn("model_dump_json", schema)
        self.assertIn("model_validate_json", schema)
        bank_loader = (ROOT / "src" / "build_memory" / "core" / "bank_loader.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("model_validate_json", bank_loader)

        videomme = (ROOT / "src" / "dataloader" / "videomme.py").read_text(encoding="utf-8")
        self.assertIn("read_parquet", videomme)

    def test_every_third_party_import_is_classified(self):
        discovered = set()
        for path in _code_files():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        discovered.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                    discovered.add(node.module.split(".")[0])
        third_party = {
            name
            for name in discovered
            if name not in sys.stdlib_module_names
            and name not in set(CODE_DIRS)
            and not name.startswith("_")
        }
        unclassified = sorted(third_party - set(self.IMPORT_TO_PACKAGE))
        self.assertEqual(
            unclassified,
            [],
            "new third-party imports must be added to requirements and IMPORT_TO_PACKAGE",
        )


class CliTests(unittest.TestCase):
    def _run_help(self, args):
        env = os.environ.copy()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + existing if existing else "")
        return subprocess.run(
            [sys.executable, *args, "--help"],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
        )

    def test_memory_builder_help_is_model_free(self):
        result = self._run_help(["-m", "src.build_memory.build_single_similarity"])
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output[-2000:])
        self.assertIn("usage:", output)
        self.assertIn("--theta", output)
        self.assertIn("--group-mode", output)
        self.assertNotIn("ModuleNotFoundError", output)

    def test_main_runner_help_is_model_free(self):
        result = self._run_help(["experiments/reveal_27b.py"])
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output[-2000:])
        self.assertIn("usage:", output)
        self.assertIn("--config", output)
        # Help must not need torch/vLLM or a real config file.
        self.assertNotIn("ModuleNotFoundError", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
