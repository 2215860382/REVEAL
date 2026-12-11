#!/usr/bin/env python3
"""Model-free, local-only preflight for third-party baseline reproduction.

The checker reads the reviewed source/protocol configs, user-supplied checkout
paths, an environment metadata JSON, model identifiers, optional credential
config paths and a benchmark manifest. It never clones, installs, executes,
downloads, decodes videos, loads models or calls the network. Credential values
are never read or printed; only presence is reported.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = ROOT / "configs" / "baselines" / "sources.yaml"
DEFAULT_PROTOCOL = ROOT / "configs" / "baselines" / "protocol.yaml"

SCHEMA_VERSION = 1
MODE = "local_model_free_preflight"


class PreflightError(ValueError):
    """Invalid CLI input or config; reported without secret/path contents."""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PreflightError(f"cannot read config: {path.name}") from exc
    except yaml.YAMLError as exc:
        raise PreflightError(f"invalid YAML in {path.name}: {str(exc).splitlines()[0]}") from exc
    if not isinstance(data, dict):
        raise PreflightError(f"config must be a mapping: {path.name}")
    return data


def parse_assignments(values: list[str] | None, option: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in values or []:
        if "=" not in raw:
            raise PreflightError(f"{option} expects METHOD=VALUE")
        key, value = raw.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            raise PreflightError(f"{option} expects a non-empty METHOD=VALUE")
        if key in out:
            raise PreflightError(f"duplicate {option} for method: {key}")
        out[key] = value
    return out


def _norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _pkg_key(value: Any) -> str:
    return str(value).strip().lower().replace("_", "-")


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"\s*\d+\s*", value):
        return int(value)
    return None


def _pick(mapping: dict, keys: list[str], default=None):
    for key in keys:
        if key in mapping:
            return mapping[key]
    return default


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- environment


def read_environment(path: Path | None) -> dict:
    if path is None:
        return {"provided": False}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PreflightError("cannot read environment JSON") from exc
    except json.JSONDecodeError as exc:
        raise PreflightError(f"invalid environment JSON: line {exc.lineno}") from exc
    if not isinstance(data, dict):
        raise PreflightError("environment JSON must be an object")

    packages = data.get("package_versions", data.get("packages", {})) or {}
    if not isinstance(packages, dict):
        raise PreflightError("environment packages must be an object")
    normalised_packages: dict[str, str | None] = {}
    for name, version in packages.items():
        if not isinstance(name, str):
            continue
        normalised_packages[_pkg_key(name)] = str(version) if version is not None else None

    executables = data.get("executables", {}) or {}
    if isinstance(executables, list):
        executables = {str(name): True for name in executables}
    if not isinstance(executables, dict):
        executables = {}
    exe_present: dict[str, bool] = {}
    for name, value in executables.items():
        exe_present[str(name).lower()] = bool(value)
    if data.get("ffmpeg_version_line"):
        exe_present.setdefault("ffmpeg", True)

    env_names = data.get("env_var_names_present", data.get("present_env_vars", [])) or []
    if not isinstance(env_names, list):
        env_names = []

    return {
        "provided": True,
        "python": str(data.get("python", data.get("python_version", ""))) or None,
        "packages": normalised_packages,
        "executables": exe_present,
        "env_var_names_present": [str(x) for x in env_names],
    }


def _version_parts(value: str) -> tuple[int, ...] | None:
    match = re.match(r"\s*v?(\d+(?:\.\d+)*)", str(value))
    if not match:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def version_satisfies(required: str | None, actual: str | None) -> bool | None:
    """Return True/False, or None when a requirement/actual pair is uncheckable."""
    if required is None:
        return True if actual is not None else None
    if actual is None:
        return False
    req = str(required).strip()
    got = _version_parts(actual)
    if got is None:
        return None
    match = re.match(r"^(==|>=|<=|>|<|~=)?\s*(.+)$", req)
    if not match:
        return None
    op, target = match.group(1) or "==", match.group(2)
    want = _version_parts(target)
    if want is None:
        return None
    if op == "==":
        if len(target.split(".")) <= 2:
            return got[: len(want)] == want
        return got == want
    if op == ">=":
        return got >= want
    if op == "<=":
        return got <= want
    if op == ">":
        return got > want
    if op == "<":
        return got < want
    if op == "~=":
        return got >= want and got[: max(1, len(want) - 1)] == want[: max(1, len(want) - 1)]
    return None


def check_env(method: dict, env: dict) -> dict:
    req = method.get("env") or {}
    report: dict[str, Any] = {
        "provided": env.get("provided", False),
        "python": {"required": req.get("python"), "actual": env.get("python"), "ok": None},
        "packages": {},
        "executables": {},
        "missing": [],
        "warnings": [],
    }
    if req.get("python"):
        ok = version_satisfies(req["python"], env.get("python"))
        report["python"]["ok"] = ok
        if ok is not True:
            report["missing"].append("python")

    for name, spec in (req.get("packages") or {}).items():
        key = _pkg_key(name)
        actual = (env.get("packages") or {}).get(key)
        ok = version_satisfies(spec, actual)
        report["packages"][name] = {"required": spec, "actual": actual, "ok": ok}
        if ok is not True:
            report["missing"].append(f"package:{name}")

    for name in req.get("executables") or []:
        key = str(name).lower()
        present = (env.get("executables") or {}).get(key)
        report["executables"][name] = {"present": present, "ok": present is True}
        if present is not True:
            report["missing"].append(f"executable:{name}")

    if req.get("note"):
        report["warnings"].append(req["note"])
    return report


# ------------------------------------------------------------------- manifest


def canonical_benchmark(raw: Any, aliases: dict) -> str | None:
    if raw is None:
        return None
    norm = _norm(raw)
    for canonical, names in aliases.items():
        if norm == _norm(canonical):
            return canonical
        if norm in {_norm(name) for name in names}:
            return canonical
    return None


def read_manifest(path: Path | None, protocol: dict) -> dict:
    manifest_cfg = protocol.get("manifest") or {}
    aliases = manifest_cfg.get("benchmark_aliases") or {}
    canonical_counts = manifest_cfg.get("canonical") or {}
    identity_fields = manifest_cfg.get("identity_fields") or {}
    if path is None:
        return {"provided": False, "status": "not_provided"}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PreflightError("cannot read manifest JSON") from exc
    except json.JSONDecodeError as exc:
        raise PreflightError(f"invalid manifest JSON: line {exc.lineno}") from exc
    if not isinstance(data, dict):
        raise PreflightError("manifest JSON must be an object")

    raw_benchmark = data.get("benchmark")
    canonical = canonical_benchmark(raw_benchmark, aliases)
    question_count = _as_int(_pick(data, identity_fields.get("question_count", [])))
    video_count = _as_int(_pick(data, identity_fields.get("video_count", [])))
    digest = _pick(data, identity_fields.get("digest", []))
    records = _pick(data, identity_fields.get("records", []), [])
    if records is None:
        records = []
    if not isinstance(records, list):
        raise PreflightError("manifest records must be a list")

    record_entries = []
    missing_identity = 0
    duplicate_sample_idx = 0
    sample_idx_seen = Counter()
    for item in records:
        if not isinstance(item, dict):
            missing_identity += 1
            continue
        entry = {key: item.get(key) for key in
                 ("sample_idx", "video_id", "question_identity_sha256", "question_id", "id")
                 if key in item}
        if not any(key in entry for key in ("question_identity_sha256", "question_id", "id")):
            missing_identity += 1
        if "sample_idx" in entry:
            sample_idx_seen[str(entry["sample_idx"])] += 1
        record_entries.append(entry)
    duplicate_sample_idx = sum(1 for count in sample_idx_seen.values() if count > 1)
    records_digest = stable_hash(record_entries) if record_entries else None

    expected = canonical_counts.get(canonical, {}) if canonical else {}
    expected_questions = _as_int(expected.get("questions"))
    expected_videos = _as_int(expected.get("videos"))
    questions_match = (question_count == expected_questions) if expected_questions is not None and question_count is not None else None
    videos_match = (video_count == expected_videos) if expected_videos is not None and video_count is not None else None
    questions_match = questions_match if questions_match is not None else False
    videos_match = videos_match if videos_match is not None else False

    missing_video_ids = data.get("missing_loaded_video_ids") or []
    missing_video_count = len(missing_video_ids) if isinstance(missing_video_ids, list) else 0
    record_count_mismatch = question_count is not None and bool(records) and len(records) != question_count

    blockers: list[str] = []
    warnings: list[str] = []
    if canonical is None:
        blockers.append("manifest_unknown_benchmark")
    if question_count is None:
        blockers.append("manifest_question_count_missing")
    elif expected_questions is None:
        blockers.append("manifest_no_canonical_count")
    elif not questions_match:
        blockers.append("manifest_question_count_mismatch")
    if video_count is None:
        blockers.append("manifest_video_count_missing")
    elif not videos_match:
        blockers.append("manifest_video_count_mismatch")
    if missing_video_count:
        blockers.append("manifest_missing_video_ids")
    if duplicate_sample_idx:
        blockers.append("manifest_duplicate_sample_idx")
    if missing_identity:
        blockers.append("manifest_identity_field_missing")
    if record_count_mismatch:
        blockers.append("manifest_record_count_mismatch")
    if canonical and not records:
        warnings.append("manifest_has_no_records; identity cannot be compared beyond counts")

    status = "match" if not blockers else "mismatch"
    if status == "match":
        status = "count_compatible_identity_unverified"
    return {
        "provided": True,
        "status": status,
        "benchmark": raw_benchmark,
        "benchmark_canonical": canonical,
        "expected": {"questions": expected_questions, "videos": expected_videos},
        "actual": {"questions": question_count, "videos": video_count},
        "questions_match": questions_match,
        "videos_match": videos_match,
        "digest_present": bool(digest),
        "digest": digest if isinstance(digest, str) else None,
        "records_present": bool(records),
        "record_count": len(records),
        "missing_identity_records": missing_identity,
        "duplicate_sample_idx": duplicate_sample_idx,
        "missing_video_ids_count": missing_video_count,
        "records_identity_digest": records_digest,
        "blockers": blockers,
        "warnings": warnings,
        "identity_strength": "count_only" if not digest else "count_plus_manifest_digest",
        "limitations": manifest_cfg.get("subset_policy"),
    }


def compare_reference(manifest: dict, reference_path: Path | None, protocol: dict) -> dict:
    if reference_path is None:
        return {"provided": False, "compared": False, "match": None, "warnings": [
            "No reference manifest supplied; counts are not proof of historical identity."
        ]}
    reference = read_manifest(reference_path, protocol)
    mismatches = []
    if reference.get("blockers"):
        return {
            "provided": True,
            "compared": True,
            "match": False,
            "mismatches": ["reference_manifest_invalid"],
            "reference_status": reference.get("status"),
            "reference_blockers": reference.get("blockers"),
        }
    for key in ("benchmark_canonical", "questions", "videos"):
        if key == "benchmark_canonical":
            left, right = manifest.get("benchmark_canonical"), reference.get("benchmark_canonical")
        else:
            left, right = manifest.get("actual", {}).get(key), reference.get("actual", {}).get(key)
        if left != right:
            mismatches.append(key)
    if manifest.get("digest") and reference.get("digest") and manifest["digest"] != reference["digest"]:
        mismatches.append("digest")
    elif manifest.get("records_identity_digest") and reference.get("records_identity_digest"):
        if manifest["records_identity_digest"] != reference["records_identity_digest"]:
            mismatches.append("records_identity_digest")
    else:
        mismatches.append("no_comparable_identity_digest")
    return {
        "provided": True,
        "compared": True,
        "match": not mismatches,
        "mismatches": mismatches,
        "reference_status": reference.get("status"),
    }


# ------------------------------------------------------------------- checker


def check_checkout(method: dict, path_text: str | None) -> dict:
    required = bool(method.get("checkout_required"))
    if path_text is None:
        return {
            "required": required, "supplied": False, "present": False,
            "required_paths": {name: False for name in method.get("required_paths", [])},
            "missing": ["README.md"] if required else [],
        }
    root = Path(path_text).expanduser()
    present = root.is_dir()
    paths = {}
    missing = []
    for rel in method.get("required_paths", []):
        ok = present and (root / rel).exists()
        paths[rel] = ok
        if not ok:
            missing.append(rel)
    optional = {}
    for rel in method.get("optional_paths", []):
        optional[rel] = bool(present and (root / rel).exists())
    return {
        "required": required,
        "supplied": True,
        "present": present,
        "required_paths": paths,
        "optional_paths": optional,
        "missing": missing,
    }


def check_model(method: dict, spec_text: str | None) -> dict:
    req = method.get("model") or {}
    expected = [str(x).lower() for x in (req.get("expected") or [])]
    match_mode = req.get("match", "contains")
    if spec_text is None:
        return {
            "provided": False, "spec": None, "expected": expected,
            "match": None, "ok": False, "requires_released_checkpoint": bool(req.get("requires_released_checkpoint")),
        }
    spec = spec_text.lower()
    if match_mode == "exact":
        ok = any(spec == item for item in expected)
    else:
        ok = any(item in spec for item in expected) if expected else None
    return {
        "provided": True,
        "spec": spec_text,
        "expected": expected,
        "match": match_mode,
        "ok": bool(ok),
        "requires_released_checkpoint": bool(req.get("requires_released_checkpoint")),
        "note": "A model-name match does not verify checkpoint weights or a successful load."
                if req.get("requires_released_checkpoint") else None,
    }


def check_credentials(method: dict, env: dict, api_config_path: str | None) -> dict:
    names = [str(name) for name in (method.get("api_env_vars") or [])]
    process_present = [name for name in names if name in os.environ]
    reported_present = [name for name in names if name in set(env.get("env_var_names_present") or [])]
    present = sorted(set(process_present + reported_present))
    missing = [name for name in names if name not in present]
    config_present = False
    if api_config_path is not None:
        config_present = Path(api_config_path).expanduser().is_file()
    required = bool(method.get("credential_config_required"))
    satisfied = (not required) or bool(present or config_present)
    return {
        "required": required,
        "api_env_var_names": names,
        "env_vars_present": present,
        "env_vars_missing": missing,
        "api_config_present": config_present,
        "satisfied": satisfied,
        "note": method.get("credential_note"),
        "secret_values_reported": False,
    }


def method_manifest_compatibility(method: dict, manifest: dict, reference: dict) -> dict:
    if not manifest.get("provided"):
        return {"status": "not_checked", "blockers": [], "warnings": []}
    blockers = list(manifest.get("blockers") or [])
    warnings = list(manifest.get("warnings") or [])
    canonical = manifest.get("benchmark_canonical")
    supported = method.get("official_task_adapters") or []
    task_supported = "*" in supported or (canonical is not None and canonical in supported)
    if canonical is not None and not task_supported:
        blockers.append("manifest_benchmark_unsupported_by_official_adapter")
    if reference.get("provided") and reference.get("match") is False:
        blockers.append("reference_manifest_mismatch")
    status = "match"
    if blockers:
        status = "mismatch"
    elif reference.get("provided") and reference.get("match") is True:
        status = "reference_identity_match"
    else:
        status = "count_compatible_identity_unverified"
    return {
        "status": status,
        "official_task_adapter_supported": task_supported,
        "official_task_adapters": supported,
        "reference_compared": bool(reference.get("provided")),
        "reference_match": reference.get("match"),
        "blockers": sorted(set(blockers)),
        "warnings": warnings,
    }


def commands_for(source: dict) -> dict:
    deps = source.get("dependencies") or {}
    run = source.get("run") or {}
    install_verified = bool(deps.get("install_verified"))
    run_verified = bool(run.get("run_verified"))
    install_commands = list(deps.get("install_commands") or []) if install_verified else []
    run_commands = list(run.get("official_entrypoints") or []) if run_verified else []
    paper_command = run.get("paper_specific_command")
    return {
        "install_verified": install_verified,
        "run_verified": run_verified,
        "install_commands": install_commands,
        "run_commands": run_commands,
        "paper_specific_command": paper_command if run_verified else None,
        "note": run.get("command_note"),
        "executed": False,
    }


def check_method(method_id: str, method: dict, source: dict, inputs: dict, env: dict,
                 manifest: dict, reference: dict) -> dict:
    blockers: list[str] = []
    warnings: list[str] = []

    checkout = check_checkout(method, inputs["checkout"].get(method_id))
    if checkout["required"] and not checkout["supplied"]:
        blockers.append("missing_checkout")
    elif checkout["supplied"] and not checkout["present"]:
        blockers.append("checkout_path_missing")
    if checkout["missing"]:
        blockers.append("missing_required_paths")

    env_report = check_env(method, env)
    if (method.get("env") or {}).get("python") or (method.get("env") or {}).get("packages") \
            or (method.get("env") or {}).get("executables"):
        if not env.get("provided"):
            blockers.append("missing_environment")
        elif env_report["missing"]:
            blockers.append("missing_environment_requirements")
    warnings.extend(env_report.get("warnings") or [])

    model = check_model(method, inputs["model"].get(method_id))
    if not model["provided"]:
        blockers.append("missing_model_spec")
    elif model["ok"] is False:
        blockers.append("model_mismatch")
    elif model["ok"] is None:
        warnings.append("model_match_uncheckable")

    credentials = check_credentials(method, env, inputs["api_config"].get(method_id))
    if not credentials["satisfied"]:
        blockers.append("missing_credential_config")

    compatibility = method_manifest_compatibility(method, manifest, reference)
    if not manifest.get("provided"):
        blockers.append("manifest_missing")
    else:
        blockers.extend(compatibility.get("blockers") or [])
    warnings.extend(compatibility.get("warnings") or [])

    adapter_blocking = bool(method.get("adapter_blocking", True))
    adapter_status = method.get("adapter_status", "unknown")
    if adapter_blocking and adapter_status not in ("ready", "not_required"):
        blockers.append(adapter_status)
    elif adapter_status not in ("ready", "not_required"):
        warnings.append("adapter_review_required_but_nonblocking")

    if model.get("requires_released_checkpoint"):
        warnings.append("released_checkpoint_must_be_confirmed_by_user")
    if not (source.get("official") or {}).get("verified"):
        warnings.append("official_source_not_fully_verified")
    if not (source.get("run") or {}).get("run_verified"):
        warnings.append("official_run_command_unverified")

    commands = commands_for(source)
    if not commands["install_verified"]:
        warnings.append("official_install_commands_unverified_or_incomplete")
    if not commands["run_verified"]:
        warnings.append("official_run_commands_unverified")

    runnable = not blockers
    return {
        "display_name": source.get("display_name", method_id),
        "source_verified": bool(source.get("verified")),
        "checkout": checkout,
        "environment": env_report,
        "model": model,
        "credentials": credentials,
        "adapter": {
            "status": adapter_status,
            "blocking": adapter_blocking,
            "notes": method.get("adapter_notes") or [],
        },
        "manifest_compatibility": compatibility,
        "commands": commands,
        "blockers": sorted(set(blockers)),
        "warnings": sorted(set(warnings)),
        "runnable": runnable,
        "status": "runnable" if runnable else "blocked",
    }


def build_report(args) -> tuple[dict, int]:
    sources_cfg = load_yaml(Path(args.sources))
    protocol = load_yaml(Path(args.protocol))
    sources = sources_cfg.get("sources") or {}
    methods = protocol.get("methods") or {}
    if not isinstance(sources, dict) or not isinstance(methods, dict):
        raise PreflightError("sources/methods must be mappings")

    for method_id, method in methods.items():
        source_id = method.get("source_id", method_id)
        if source_id not in sources:
            raise PreflightError(f"method {method_id} references unknown source {source_id}")

    selected = list(methods)
    if args.method:
        selected = []
        for name in args.method:
            if name not in methods:
                raise PreflightError(f"unknown method: {name}")
            selected.append(name)
        selected = list(dict.fromkeys(selected))

    inputs = {
        "checkout": parse_assignments(args.checkout, "--checkout"),
        "env": parse_assignments(args.env, "--env"),
        "model": parse_assignments(args.model, "--model"),
        "api_config": parse_assignments(args.api_config, "--api-config"),
    }
    for option, mapping in inputs.items():
        unknown = sorted(set(mapping) - set(methods))
        if unknown:
            raise PreflightError(f"--{option.replace('_', '-')} names unknown method(s): {', '.join(unknown)}")

    default_env = read_environment(None)
    manifest = read_manifest(Path(args.manifest) if args.manifest else None, protocol)
    reference = compare_reference(manifest, Path(args.reference_manifest) if args.reference_manifest else None, protocol)

    per_method = {}
    for method_id in selected:
        env = default_env
        if method_id in inputs["env"]:
            env = read_environment(Path(inputs["env"][method_id]))
        per_method[method_id] = check_method(
            method_id, methods[method_id], sources[methods[method_id].get("source_id", method_id)],
            inputs, env, manifest, reference,
        )

    runnable = [name for name, item in per_method.items() if item["runnable"]]
    blocked = [name for name, item in per_method.items() if not item["runnable"]]
    warning_count = sum(len(item["warnings"]) for item in per_method.values())
    report = {
        "schema_version": SCHEMA_VERSION,
        "kind": "external_baseline_preflight_report",
        "generated_utc": _now(),
        "mode": MODE,
        "inputs": {
            "sources": Path(args.sources).name,
            "protocol": Path(args.protocol).name,
            "manifest_supplied": bool(args.manifest),
            "reference_manifest_supplied": bool(args.reference_manifest),
            "methods_requested": selected,
            "checkouts_supplied": sorted(inputs["checkout"]),
            "environments_supplied": sorted(inputs["env"]),
            "models_supplied": sorted(inputs["model"]),
            "api_configs_supplied": sorted(inputs["api_config"]),
        },
        "policy": {
            "network": False,
            "clone": False,
            "install": False,
            "execute": False,
            "load_models": False,
            "decode_videos": False,
            "secret_values_reported": False,
        },
        "summary": {
            "methods_checked": len(selected),
            "runnable": len(runnable),
            "blocked": len(blocked),
            "runnable_methods": runnable,
            "blocked_methods": blocked,
            "warning_count": warning_count,
            "manifest_status": manifest.get("status"),
            "identity_strength": reference.get("match") if reference.get("provided") else None,
        },
        "manifest": manifest,
        "reference_manifest": reference,
        "methods": per_method,
        "limitations": [
            "A pass proves only local presence/count compatibility, not a successful run or historical result.",
            "No model/checkpoint load, video decode, benchmark score or API call is performed.",
            "Counts do not prove identical question/video identities unless a reference digest matches.",
            "Commands are copied from verified official READMEs and are never executed by this tool.",
        ],
    }
    exit_code = 0 if not blocked else 1
    return report, exit_code


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Local-only, model-free preflight for third-party long-video baselines. "
                    "No network, clone, install, execution, video decode or model load.",
    )
    ap.add_argument("--sources", type=Path, default=DEFAULT_SOURCES,
                    help="reviewed sources YAML (default: configs/baselines/sources.yaml)")
    ap.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL,
                    help="reviewed protocol YAML (default: configs/baselines/protocol.yaml)")
    ap.add_argument("--checkout", action="append", metavar="METHOD=PATH",
                    help="existing third-party checkout; repeatable")
    ap.add_argument("--env", action="append", metavar="METHOD=JSON",
                    help="environment metadata JSON, e.g. tools/capture_environment.py output; repeatable")
    ap.add_argument("--model", action="append", metavar="METHOD=SPEC",
                    help="served model/checkpoint identifier; repeatable")
    ap.add_argument("--api-config", action="append", metavar="METHOD=PATH",
                    help="credential config path; only existence is checked, contents are never read")
    ap.add_argument("--manifest", type=Path,
                    help="benchmark manifest JSON (tools/inspect_dataset.py output or compatible)")
    ap.add_argument("--reference-manifest", type=Path,
                    help="optional reference manifest for identity comparison")
    ap.add_argument("--method", action="append",
                    help="limit to a method id; repeatable")
    ap.add_argument("--out", type=Path,
                    help="also write the JSON report to this path")
    ap.add_argument("--pretty", action="store_true", default=True,
                    help="pretty-print JSON (default)")
    ap.add_argument("--compact", dest="pretty", action="store_false",
                    help="emit compact JSON")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report, exit_code = build_report(args)
    except PreflightError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(report, ensure_ascii=False, indent=2 if args.pretty else None,
                      sort_keys=False)
    print(text)
    if args.out:
        try:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write report: {type(exc).__name__}", file=sys.stderr)
            return 2
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
