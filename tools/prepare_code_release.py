#!/usr/bin/env python3
"""Create and verify a local, allowlisted REVEAL code-preparation archive.

Does not publish, sign, select a license, run models, change experimental results,
or rewrite the source tree. Real dataset/model paths and outputs are excluded.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EPOCH = (2024, 1, 1, 0, 0, 0)
SECRET_PATTERNS = {
    "overleaf-token": re.compile(r"\bolp_[A-Za-z0-9_]{12,}"),
    "openai-style-token": re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    "github-token": re.compile(r"\b(?:ghp_|github_pat_)[A-Za-z0-9_]{20,}"),
    "private-key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "url-userinfo": re.compile(r"https?://[^/\s:@]+:[^/\s@]+@"),
    "private-address": re.compile(r"(?<![\d.])(?:10\.(?:\d{1,3}\.){2}\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?![\d.])"),
    "user-absolute-path": re.compile(r"/(?:home\d*|Users|cpfsprod)/[A-Za-z0-9_.-]+"),
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_text(*args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True)
    return proc.stdout.strip() if proc.returncode == 0 else "unavailable"


def collect() -> dict[str, bytes]:
    required = ["LICENSE", "README.md", "METHOD.md", "requirements.txt", "CAMERA_READY_CHECKLIST.md",
                "docs/REPRODUCTION.md", "docs/THIRD_PARTY_NOTICES.md", ".gitignore",
                "scripts/run_build.sh", "scripts/run_rubric.sh", "scripts/run_eval.sh",
                "scripts/run_eval_direct.sh", "scripts/start_embed_server.py",
                "tests/test_release_smoke.py", "tools/prepare_code_release.py",
                "tools/analyze_results.py", "tools/capture_environment.py", "tools/inspect_dataset.py",
                "outputs/rubric/rubric_library.yaml",
                "experiments/evidence_volume.py", "experiments/oracle_calibration.py",
                "tools/analyze_studies.py", "tools/analyze_oracle.py", "tools/development_workflow.py",
                "tools/measure_run.py", "tools/check_external_baselines.py", "scripts/lvb_json2srt.py",
                "src/dataloader/development.py", "src/utils/usage.py",
                "configs/studies/evidence_volume.yaml", "configs/studies/oracle_calibration.yaml",
                "configs/baselines/sources.yaml", "configs/baselines/protocol.yaml"]
    result = {}
    for name in required:
        p = ROOT / name
        if not p.is_file() or p.is_symlink():
            raise ValueError(f"required preparation file missing or symlinked: {name}")
        result[name] = p.read_bytes()
    for folder in ["src", "experiments", "tests", "configs/examples", "configs/studies", "configs/baselines", "docs", "scripts", "tools"]:
        for p in sorted((ROOT / folder).rglob("*")):
            if p.is_file() and p.suffix in {".py", ".sh", ".md", ".yaml", ".yml"} and "__pycache__" not in p.parts:
                if p.is_symlink():
                    raise ValueError("symlink not allowed in release: " + p.relative_to(ROOT).as_posix())
                result[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    # Ship the final runtime pool only; keep historical/development rubrics local.
    # LICENSE is required above and copied verbatim, with third-party notices.
    if not any(n.startswith("configs/examples/") for n in result):
        raise ValueError("no portable example configurations were prepared")
    return result


def inspect_files(files: dict[str, bytes]) -> dict:
    problems = []
    parsed = 0
    for name, data in files.items():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts:
            problems.append({"path": name, "issue": "unsafe member name"})
        text = data.decode("utf-8")
        if name.endswith(".py"):
            ast.parse(text, filename=name)
            parsed += 1
        for label, pat in SECRET_PATTERNS.items():
            for line, content in enumerate(text.splitlines(), 1):
                if pat.search(content):
                    problems.append({"path": name, "line": line, "issue": label})
        if name.endswith(".sh"):
            check = subprocess.run(["bash", "-n", str(ROOT / name)], capture_output=True)
            if check.returncode:
                problems.append({"path": name, "issue": "bash syntax error"})
    if problems:
        # Never include the matched values in reports or error messages.
        raise ValueError("allowlist/security/syntax check failed: " + json.dumps(problems))
    return {"python_files_parsed": parsed, "security_or_path_findings": [],
            "shell_syntax_passed": True}


def make_zip(files: dict[str, bytes], dest: Path) -> None:
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo("REVEAL/" + name, date_time=EPOCH)
            info.compress_type = zipfile.ZIP_DEFLATED
            mode = 0o755 if name.endswith(".sh") else 0o644
            info.external_attr = (0o100000 | mode) << 16
            z.writestr(info, data)


def run_check(cmd: list[str], cwd: Path, log: Path) -> dict:
    env = os.environ.copy()
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(cwd)})
    proc = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True, timeout=180)
    output = proc.stdout + proc.stderr
    for pattern in SECRET_PATTERNS.values():
        output = pattern.sub("[REDACTED]", output)
    log.write_text(output)
    return {"command": cmd, "returncode": proc.returncode, "log": log.name}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT,
                    help="Archive directory (default: repository root)")
    ap.add_argument("--checks-dir", type=Path, default=ROOT / ".code_release_checks",
                    help="Local test/manifest logs; not part of the archive or public source")
    args = ap.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    checks_dir = args.checks_dir.resolve()
    checks_dir.mkdir(parents=True, exist_ok=True)
    files = collect()
    static = inspect_files(files)
    manifest = {
        "status": "LOCAL_PREPARATION_ONLY_NOT_PUBLIC_RELEASE",
        "source_commit": git_text("rev-parse", "HEAD"),
        "source_worktree_dirty": bool(git_text("status", "--porcelain", "--untracked-files=no")),
        "license_file_present": "LICENSE" in files,
        "historical_results_reproduced": False,
        "models_or_datasets_included": False,
        "all_paper_experiment_code_claimed": False,
        "license": "MIT",
        "copyright": "Copyright (c) 2026 Caijun Yan",
        "author_license_approval_received": True,
        "author_publication_time_github_commitment_confirmed": True,
        "license_application_pending_copyright_holder_and_rights_confirmation": False,
        "experiment_coverage": "docs/REPRODUCTION.md",
        "license_status": "LICENSE",
        "files": {name: {"sha256": digest(data), "bytes": len(data)} for name, data in sorted(files.items())},
        "scope_note": "MIT-licensed public-tree source snapshot with file hashes and retained third-party notices; paper archives and this archive itself are excluded. Current core code, portable examples, analysis and model-free checks; includes new explicit experiment/development/measurement workflows, not all original experiment protocols or external adapters. No historical-result audit or model run. Author approved MIT and copyright line; no GitHub upload performed. See coverage and third-party notices.",
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    files["CODE_MANIFEST.json"] = manifest_bytes
    (ROOT / "CODE_MANIFEST.json").write_bytes(manifest_bytes)
    dest = out / "REVEAL_code.zip"
    make_zip(files, dest)
    with tempfile.TemporaryDirectory(prefix="reveal-code-check-", dir=checks_dir) as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(dest) as z:
            for n in z.namelist():
                p = PurePosixPath(n)
                if p.is_absolute() or ".." in p.parts:
                    raise ValueError("unsafe archive member")
            z.extractall(tmp_path)
        extracted = tmp_path / "REVEAL"
        if any((extracted / name).read_bytes() != data for name, data in files.items()):
            raise ValueError("extraction hash mismatch")
        checks = [run_check([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                            extracted, checks_dir / "MODEL_FREE_TESTS.log")]
        for tool in ["analyze_results.py", "inspect_dataset.py", "capture_environment.py",
                     "analyze_studies.py", "analyze_oracle.py", "development_workflow.py",
                     "measure_run.py", "check_external_baselines.py"]:
            checks.append(run_check([sys.executable, "tools/" + tool, "--help"], extracted,
                                    checks_dir / (tool + ".help.log")))
        for script in ["run_build.sh", "run_rubric.sh", "run_eval.sh", "run_eval_direct.sh"]:
            checks.append(run_check(["bash", "scripts/" + script, "--help"], extracted,
                                    checks_dir / (script + ".help.log")))
        for entry in ["experiments/evidence_volume.py", "experiments/oracle_calibration.py", "scripts/lvb_json2srt.py"]:
            checks.append(run_check([sys.executable, entry, "--help"], extracted,
                                    checks_dir / (Path(entry).stem + ".help.log")))
    passed = all(c["returncode"] == 0 for c in checks)
    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PREPARATION_CHECKS_PASSED_NOT_PUBLIC_RELEASE" if passed else "PREPARATION_CHECKS_FAILED",
        "archive": dest.name, "bytes": dest.stat().st_size, "sha256": digest(dest.read_bytes()),
        "file_count": len(files), "static": static, "fresh_extract_matches_sources": True,
        "checks": checks, "license_pending": "LICENSE" not in files,
        "model_experiments_run": False, "published": False,
    }
    (checks_dir / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    (checks_dir / "CHECKS.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
