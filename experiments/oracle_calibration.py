#!/usr/bin/env python3
"""Retrieval-free caption/frame oracle calibration over fixed baseline verdict groups.

This is a NEW evaluation protocol, not a re-run of the paper's calibration numbers.
It takes an existing baseline result JSONL, fixes each question's group from the
*last* verdict the baseline already produced (SUFFICIENT vs INSUFFICIENT), and then
answers the same questions twice from authorized oracle evidence:

  caption_only  : authorized gold captions only.
  caption_frame : the same captions plus explicitly supplied, real, readable frames
                  (normally extracted from the target-time interval).

The baseline is never modified, re-graded or re-grouped. Oracle answers are used only
for scoring; no gold answer is ever placed into the answerer request. Missing oracle
rows, identity mismatches, missing/unreadable frames and model failures are separate,
explicit records rather than silently shrinking a denominator.

Oracle JSONL contract (one JSON object per line). Required fields:

  sample_idx      int, same identity component as the baseline record
  video_id        str, same identity component as the baseline record
  question        str, must match the baseline question
  candidates      list[str], must match the baseline candidates
  captions        list[str], authorized gold captions (may be empty only if the arm
                  is declared missing; it is never silently replaced by retrieval text)
  frame_paths     list[str], real image files (absolute, or relative to --frame-root)
  oracle_source   str|object, provenance of the oracle evidence (annotation release,
                  extraction tool/version, etc.). Never a paper-name placeholder.
  target_time     object|str, the target-time annotation used to build the evidence.
                  Its upstream schema is deliberately not guessed or parsed here.

Optional ``frame_timestamps`` is accepted for provenance but is currently unused.
Rows with answer/gold-like FIELDS are rejected. Caption text that is literally equal
to the baseline gold answer is *not* proof of leakage (a valid independent annotation
can be exactly that short string), so it is recorded as an explicit warning/risk and
the row still runs. Independent oracle_source/target_time/provenance validation is
still required; captions are assumed to be authorized annotation text supplied by the
caller, not a memory narrative.

Default mode is plan/preflight and never imports a model client. Only ``--execute``
constructs the real VLM client. Tests can bypass model construction by calling
``execute_calibration(..., answerer=...)`` with a fake answerer object exposing
``answer(question, candidates, evidence_texts, **kwargs)``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Iterable

# Allow both ``python -m experiments.oracle_calibration`` and direct script use.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SUFFICIENT_LABELS = {"SUFFICIENT", "FULLY_SUFFICIENT", "ANSWER_SUFFICIENT"}
INSUFFICIENT_LABELS = {"INSUFFICIENT", "PARTIAL", "NOT_SUFFICIENT"}
DEFAULT_ARMS = ("caption_only", "caption_frame")
REQUIRED_ORACLE_FIELDS = (
    "sample_idx", "video_id", "question", "candidates",
    "captions", "frame_paths", "oracle_source", "target_time",
)
# If any of these appear in an oracle row, the row cannot be trusted to contain
# annotation captions rather than the gold answer. Reject instead of guessing.
FORBIDDEN_ORACLE_KEYS = {
    "answer", "answers", "gold", "gold_answer", "gold_caption", "gold_captions",
    "correct", "correct_answer", "correct_choice", "correct_option", "label",
    "prediction", "pred_letter", "pred_text",
}
PROTOCOL_NOTICE = (
    "New retrieval-free caption/frame oracle calibration protocol over the fixed "
    "final-verdict groups of an existing baseline. Results are not the paper's "
    "original +1.4/+6.5 caption+frame recovery values and must not be reported as "
    "a reproduction of them. Caption text that happens to equal the baseline gold "
    "answer is NOT treated as proof of leakage (a legitimate independent annotation "
    "may be exactly that short string); it is emitted as an explicit warning/risk. "
    "Callers must independently validate oracle_source, target_time and authorized "
    "annotation provenance. Only gold-like FIELDS are hard-rejected."
)
PAPER_REFERENCE = {
    "groups": ["SUFFICIENT", "INSUFFICIENT"],
    "paper_sufficient_share": 0.487,
    "paper_insufficient_share": 0.513,
    "paper_baseline_accuracy": {"SUFFICIENT": 0.767, "INSUFFICIENT": 0.571},
    "paper_caption_only_accuracy": {"SUFFICIENT": 0.726, "INSUFFICIENT": 0.584},
    "paper_caption_frame_recovery_points": {"SUFFICIENT": 1.4, "INSUFFICIENT": 6.5},
    "reproduced_here": False,
}


# ── generic I/O ────────────────────────────────────────────────────────────────

def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: str | Path) -> dict[str, Any]:
    """Read JSONL, separating header rows and malformed lines (never dropping silently)."""
    path = Path(path)
    headers: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    malformed: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                malformed.append({"line": lineno, "error": f"invalid JSON: {exc}"})
                continue
            if not isinstance(value, dict):
                malformed.append({"line": lineno, "error": "JSON value is not an object"})
                continue
            if value.get("record_type") in {"header", "oracle_calibration_meta"}:
                headers.append(value)
            else:
                rows.append({"_line": lineno, **value})
    return {"path": str(path), "headers": headers, "rows": rows, "malformed": malformed}


def _norm_text(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def _norm_candidates(value: Any) -> list[str] | None:
    if not isinstance(value, (list, tuple)):
        return None
    out = [_norm_text(item) for item in value]
    if not out or any(not item for item in out):
        return None
    return out


def _identity_key(video_id: Any, sample_idx: Any) -> tuple[str, int] | None:
    if isinstance(sample_idx, bool) or not isinstance(sample_idx, int):
        return None
    vid = str(video_id or "").strip()
    if not vid:
        return None
    return vid, sample_idx


def identity_sha256(records: Iterable[dict[str, Any]]) -> str:
    """SHA-256 over sorted (video_id, sample_idx, question, candidates)."""
    items = []
    for rec in records:
        items.append([
            str(rec.get("video_id", "")), rec.get("sample_idx"),
            _norm_text(rec.get("question")), _norm_candidates(rec.get("candidates")),
        ])
    payload = json.dumps(sorted(items, key=lambda x: json.dumps(x, sort_keys=True)),
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ── baseline contract ──────────────────────────────────────────────────────────

def baseline_final_group(record: dict[str, Any]) -> tuple[str | None, str]:
    """Return (group, reason). Group comes only from the baseline's final verdict."""
    if isinstance(record.get("error"), str) and record["error"].strip():
        return None, "baseline_error"
    trace = record.get("trace_iters")
    if not isinstance(trace, list) or not trace:
        return None, "missing_final_verdict"
    last = trace[-1]
    if not isinstance(last, dict):
        return None, "malformed_final_verdict"
    raw = str(last.get("verdict") or "").strip().upper()
    if raw in SUFFICIENT_LABELS:
        return "SUFFICIENT", raw
    if raw in INSUFFICIENT_LABELS:
        return "INSUFFICIENT", raw
    return None, f"unknown_final_verdict:{raw or '<empty>'}"


def _baseline_correct(record: dict[str, Any]) -> tuple[bool | None, str]:
    """Recompute from prediction + gold; gold is scoring-only."""
    if isinstance(record.get("error"), str) and record["error"].strip():
        return None, "baseline_error"
    gold = record.get("gold_answer", record.get("gold"))
    if gold is None or not _norm_text(gold):
        return None, "missing_gold"
    pred_text = _norm_text(record.get("pred_text"))
    if not pred_text and record.get("pred_letter"):
        candidates = _norm_candidates(record.get("candidates"))
        letter = str(record["pred_letter"]).strip().upper()[:1]
        if candidates and "A" <= letter <= chr(ord("A") + len(candidates) - 1):
            pred_text = candidates[ord(letter) - ord("A")]
    if not pred_text:
        return None, "missing_prediction"
    return pred_text == _norm_text(gold), "ok"


def baseline_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    by_group: dict[str, dict[str, int]] = {
        "SUFFICIENT": {"n": 0, "scorable": 0, "unscorable": 0},
        "INSUFFICIENT": {"n": 0, "scorable": 0, "unscorable": 0},
    }
    seen: set[tuple[str, int]] = set()
    duplicates: list[dict[str, Any]] = []
    invalid_keys = 0
    for rec in records:
        key = _identity_key(rec.get("video_id"), rec.get("sample_idx"))
        if key is None:
            invalid_keys += 1
        elif key in seen:
            duplicates.append({"video_id": key[0], "sample_idx": key[1]})
        else:
            seen.add(key)
        group, reason = baseline_final_group(rec)
        reasons[reason if group is None else f"group:{group}"] += 1
        if group is None:
            continue
        groups[group] += 1
        correct, score_reason = _baseline_correct(rec)
        by_group[group]["n"] += 1
        if correct is None:
            by_group[group]["unscorable"] += 1
            reasons[score_reason] += 1
        else:
            by_group[group]["scorable"] += 1
    return {
        "n_records": len(records),
        "n_headers_skipped": 0,
        "invalid_identity_keys": invalid_keys,
        "duplicate_identity_keys": duplicates,
        "groups": dict(sorted(groups.items())),
        "by_group": by_group,
        "reasons": dict(sorted(reasons.items())),
    }


# ── oracle contract ────────────────────────────────────────────────────────────

def validate_oracle_row(row: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate the explicit oracle schema. Returns (normalized, errors)."""
    errors: list[str] = []
    if not isinstance(row, dict):
        return None, ["row is not an object"]
    forbidden = sorted(k for k in row if k in FORBIDDEN_ORACLE_KEYS)
    if forbidden:
        errors.append("forbidden_gold_field:" + ",".join(forbidden))
    missing = [k for k in REQUIRED_ORACLE_FIELDS if k not in row]
    if missing:
        errors.append("missing_required_field:" + ",".join(missing))
    sample_idx = row.get("sample_idx")
    key = _identity_key(row.get("video_id"), sample_idx)
    if key is None:
        errors.append("invalid_identity")
    question = _norm_text(row.get("question"))
    if not question:
        errors.append("empty_question")
    candidates = _norm_candidates(row.get("candidates"))
    if candidates is None:
        errors.append("invalid_candidates")
    captions = row.get("captions")
    if not isinstance(captions, (list, tuple)):
        errors.append("captions_not_list")
        captions = []
    else:
        cleaned = []
        for i, cap in enumerate(captions):
            if not isinstance(cap, str) or not cap.strip():
                errors.append(f"invalid_caption:{i}")
                continue
            cleaned.append(cap.strip())
        captions = cleaned
    frames = row.get("frame_paths")
    if not isinstance(frames, (list, tuple)):
        errors.append("frame_paths_not_list")
        frames = []
    else:
        cleaned_frames = []
        for i, path in enumerate(frames):
            if not isinstance(path, str) or not path.strip():
                errors.append(f"invalid_frame_path:{i}")
                continue
            cleaned_frames.append(path.strip())
        frames = cleaned_frames
    source = row.get("oracle_source")
    if not source:
        errors.append("missing_oracle_source")
    target_time = row.get("target_time")
    if target_time is None:
        errors.append("missing_target_time")
    if errors:
        return None, errors
    return {
        "sample_idx": key[1],
        "video_id": key[0],
        "question": question,
        "candidates": candidates,
        "captions": captions,
        "frame_paths": frames,
        "oracle_source": source,
        "target_time": target_time,
        "frame_timestamps": row.get("frame_timestamps"),
        "_line": row.get("_line"),
    }, []


def load_oracle_rows(path: str | Path) -> dict[str, Any]:
    raw = read_jsonl(path)
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    duplicates: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    for row in raw["rows"]:
        normalized, errors = validate_oracle_row(row)
        if normalized is None:
            invalid.append({
                "line": row.get("_line"),
                "video_id": row.get("video_id"),
                "sample_idx": row.get("sample_idx"),
                "errors": errors,
            })
            continue
        key = (normalized["video_id"], normalized["sample_idx"])
        if key in by_key:
            duplicates.append({"video_id": key[0], "sample_idx": key[1]})
            continue
        by_key[key] = normalized
        valid_rows.append(normalized)
    return {
        "path": str(path),
        "n_rows": len(raw["rows"]),
        "n_valid": len(valid_rows),
        "by_key": by_key,
        "duplicates": duplicates,
        "invalid": invalid,
        "malformed": raw["malformed"],
        "valid_rows": valid_rows,
    }


# ── image loading (real files only) ───────────────────────────────────────────

def _resolve_frame(path: str, frame_root: str | Path | None) -> Path:
    p = Path(path)
    if not p.is_absolute() and frame_root:
        return Path(frame_root) / p
    return p


def load_frames(
    paths: list[str],
    frame_root: str | Path | None = None,
) -> tuple[list[Any], list[str], list[str]]:
    """Load real images with the repository's existing keyframe reader.

    Returns (images, missing_paths, unreadable_errors). Never fabricates a frame.
    """
    from experiments.core._keyframes import load_keyframe_pil

    images: list[Any] = []
    missing: list[str] = []
    errors: list[str] = []
    for raw_path in paths:
        resolved = _resolve_frame(raw_path, frame_root)
        if not resolved.is_file():
            missing.append(str(resolved))
            continue
        try:
            image = load_keyframe_pil(str(resolved))
            if image is None:
                errors.append(f"unreadable:{resolved}")
                continue
            image.load()
            images.append(image)
        except Exception as exc:  # corrupt / undecodable image
            errors.append(f"unreadable:{resolved}:{type(exc).__name__}:{exc}")
    return images, missing, errors


def _frame_probe(paths: list[str], frame_root: str | Path | None) -> dict[str, Any]:
    if not paths:
        return {"ready": False, "n_frames": 0, "missing": [], "errors": ["no_frame_paths"]}
    images, missing, errors = load_frames(paths, frame_root)
    return {
        "ready": bool(images) and not missing and not errors,
        "n_frames": len(images),
        "missing": missing,
        "errors": errors,
    }


# ── planning ──────────────────────────────────────────────────────────────────

def _oracle_identity_matches(baseline: dict[str, Any], oracle: dict[str, Any]) -> tuple[bool, str]:
    if _norm_text(baseline.get("question")) != oracle["question"]:
        return False, "question_mismatch"
    base_candidates = _norm_candidates(baseline.get("candidates"))
    if base_candidates != oracle["candidates"]:
        return False, "candidates_mismatch"
    return True, "ok"


def _empty_group_plan() -> dict[str, Any]:
    return {
        "baseline_n": 0,
        "baseline_scorable": 0,
        "baseline_unscorable": 0,
        "oracle_matched": 0,
        "missing_oracle": 0,
        "identity_mismatch": 0,
        "caption_ready": 0,
        "frame_ready": 0,
        "missing_captions": 0,
        "caption_equals_gold_warnings": 0,
        "missing_images": 0,
    }


def plan_calibration(
    baseline_records: list[dict[str, Any]],
    oracle: dict[str, Any],
    frame_root: str | Path | None = None,
    limit: int | None = None,
    check_images: bool = True,
) -> dict[str, Any]:
    """Model-free preflight: fixed groups, coverage, identity and image readiness."""
    base_summary = baseline_summary(baseline_records)
    groups = {"SUFFICIENT": _empty_group_plan(), "INSUFFICIENT": _empty_group_plan()}
    records = []
    seen_keys: set[tuple[str, int]] = set()
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    n_considered = 0
    for rec in baseline_records:
        if limit is not None and n_considered >= limit:
            break
        n_considered += 1
        key = _identity_key(rec.get("video_id"), rec.get("sample_idx"))
        group, group_reason = baseline_final_group(rec)
        item = {
            "video_id": rec.get("video_id"),
            "sample_idx": rec.get("sample_idx"),
            "group": group,
            "group_reason": group_reason,
            "baseline_correct": _baseline_correct(rec)[0],
            "oracle_present": False,
            "identity_ok": False,
            "identity_reason": "not_checked",
            "caption_ready": False,
            "frame_ready": False,
            "frame_missing": [],
            "frame_errors": [],
        }
        if key is None:
            item["identity_reason"] = "invalid_baseline_identity"
            errors.append({"scope": "baseline", "code": "invalid_identity", "video_id": rec.get("video_id"),
                           "sample_idx": rec.get("sample_idx")})
            records.append(item)
            continue
        if key in seen_keys:
            errors.append({"scope": "baseline", "code": "duplicate_identity", "video_id": key[0],
                           "sample_idx": key[1]})
            records.append(item)
            continue
        seen_keys.add(key)
        if group is None:
            errors.append({"scope": "sample", "code": group_reason, "video_id": key[0],
                           "sample_idx": key[1]})
            records.append(item)
            continue
        gp = groups[group]
        gp["baseline_n"] += 1
        correct, score_reason = _baseline_correct(rec)
        if correct is None:
            gp["baseline_unscorable"] += 1
            errors.append({"scope": "sample", "code": score_reason, "video_id": key[0],
                           "sample_idx": key[1]})
        else:
            gp["baseline_scorable"] += 1
        oracle_row = oracle["by_key"].get(key)
        if oracle_row is None:
            gp["missing_oracle"] += 1
            errors.append({"scope": "sample", "code": "missing_oracle_row", "video_id": key[0],
                           "sample_idx": key[1]})
            records.append(item)
            continue
        item["oracle_present"] = True
        gp["oracle_matched"] += 1
        match, reason = _oracle_identity_matches(rec, oracle_row)
        item["identity_reason"] = reason
        item["identity_ok"] = match
        if not match:
            gp["identity_mismatch"] += 1
            errors.append({"scope": "sample", "code": f"identity_{reason}", "video_id": key[0],
                           "sample_idx": key[1]})
            records.append(item)
            continue
        gold_text = _norm_text(rec.get("gold_answer", rec.get("gold")))
        if gold_text and any(_norm_text(cap) == gold_text for cap in oracle_row["captions"]):
            # Literal equality is a risk signal, not proof of leakage. Keep the row.
            gp["caption_equals_gold_warnings"] += 1
            warnings.append({"scope": "sample", "code": "caption_equals_gold_answer",
                             "video_id": key[0], "sample_idx": key[1],
                             "detail": "captions contain the normalized baseline gold answer; "
                                       "verify independent authorized source and target_time"})
        if not oracle_row["captions"]:
            gp["missing_captions"] += 1
            errors.append({"scope": "caption_only", "code": "missing_captions",
                           "video_id": key[0], "sample_idx": key[1]})
        else:
            item["caption_ready"] = True
            gp["caption_ready"] += 1
        if not oracle_row["frame_paths"]:
            gp["missing_images"] += 1
            errors.append({"scope": "caption_frame", "code": "missing_frame_paths",
                           "video_id": key[0], "sample_idx": key[1]})
        elif check_images:
            probe = _frame_probe(oracle_row["frame_paths"], frame_root)
            item["frame_missing"] = probe["missing"]
            item["frame_errors"] = probe["errors"]
            if probe["ready"] and item["caption_ready"]:
                item["frame_ready"] = True
                gp["frame_ready"] += 1
            else:
                gp["missing_images"] += 1
                code = "unreadable_images" if not probe["missing"] else "missing_images"
                if not item["caption_ready"]:
                    code = "missing_captions"
                errors.append({"scope": "caption_frame", "code": code, "video_id": key[0],
                               "sample_idx": key[1], "missing": probe["missing"],
                               "errors": probe["errors"]})
        records.append(item)
    oracle_keys = set(oracle["by_key"])
    baseline_keys = {_identity_key(r.get("video_id"), r.get("sample_idx")) for r in baseline_records}
    orphans = sorted(oracle_keys - baseline_keys)
    for vid, sidx in orphans:
        errors.append({"scope": "oracle", "code": "oracle_not_in_baseline", "video_id": vid,
                       "sample_idx": sidx})
    for dup in oracle["duplicates"]:
        errors.append({"scope": "oracle", "code": "duplicate_oracle_row", **dup})
    for bad in oracle["invalid"]:
        errors.append({"scope": "oracle", "code": "invalid_oracle_row", **bad})
    for bad in oracle["malformed"]:
        errors.append({"scope": "oracle", "code": "malformed_jsonl", **bad})

    total_by_group = {g: groups[g]["baseline_n"] for g in groups}
    return {
        "mode": "plan",
        "model_loaded": False,
        "baseline": {
            **{k: v for k, v in base_summary.items() if k != "groups"},
            "n_considered": n_considered,
            "identity_sha256": identity_sha256(baseline_records),
        },
        "oracle": {
            "n_rows": oracle["n_rows"],
            "n_valid": oracle["n_valid"],
            "n_duplicates": len(oracle["duplicates"]),
            "n_invalid": len(oracle["invalid"]),
            "n_malformed": len(oracle["malformed"]),
        },
        "groups": groups,
        "fixed_group_sizes": total_by_group,
        "baseline_group_sizes_full": {g: int(base_summary["groups"].get(g, 0))
                                      for g in ("SUFFICIENT", "INSUFFICIENT")},
        "n_orphan_oracle_rows": len(orphans),
        "n_errors": len(errors),
        "error_counts": dict(sorted(Counter(e["code"] for e in errors).items())),
        "errors": errors,
        "n_warnings": len(warnings),
        "warning_counts": dict(sorted(Counter(w["code"] for w in warnings).items())),
        "warnings": warnings,
        "records": records,
        "protocol_notice": PROTOCOL_NOTICE,
        "paper_reference": PAPER_REFERENCE,
    }


# ── execution ─────────────────────────────────────────────────────────────────

def _score_letter(result: dict[str, Any], candidates: list[str]) -> tuple[str, str, bool | None, str]:
    from src.eval.parse_answer import candidate_text_for_letter, parse_letter

    raw = str((result or {}).get("answer") or (result or {}).get("raw") or "").strip()
    letter = parse_letter(raw, len(candidates)) if raw else None
    if not letter:
        return raw[:16], "", None, "unparseable_answer"
    pred_text = candidate_text_for_letter(letter, candidates)
    return letter, pred_text, None, "ok"


def _run_arm(
    answerer: Any,
    row: dict[str, Any],
    arm: str,
    frame_root: str | Path | None,
) -> dict[str, Any]:
    if not row["captions"]:
        return {"status": "missing_captions", "error": "captions list is empty"}
    frames: list[Any] = []
    missing: list[str] = []
    frame_errors: list[str] = []
    if arm == "caption_frame":
        if not row["frame_paths"]:
            return {"status": "missing_images", "error": "frame_paths list is empty",
                    "missing_frames": [], "frame_errors": []}
        frames, missing, frame_errors = load_frames(row["frame_paths"], frame_root)
        if missing or frame_errors or not frames:
            return {
                "status": "missing_images",
                "error": "caption+frame requires non-empty readable real images",
                "missing_frames": missing,
                "frame_errors": frame_errors,
                "n_frames": len(frames),
            }
    started = time.time()
    try:
        result = answerer.answer(
            row["question"],
            row["candidates"],
            list(row["captions"]),
            keyframe_images=frames,
            keyframe_chunk_ids=list(range(len(frames))),
            keyframe_ts=[],
            evidence_chunk_ids=[],
            question_first=True,
        )
    except Exception as exc:
        return {"status": "answerer_error", "error": f"{type(exc).__name__}: {exc}",
                "elapsed": round(time.time() - started, 4),
                "n_frames": len(frames)}
    letter, pred_text, _, parse_status = _score_letter(result, row["candidates"])
    if parse_status != "ok":
        return {"status": "unparseable_answer", "answer": letter,
                "elapsed": round(time.time() - started, 4), "n_frames": len(frames)}
    return {
        "status": "ok",
        "pred_letter": letter,
        "pred_text": pred_text,
        "n_captions": len(row["captions"]),
        "n_frames": len(frames),
        "elapsed": round(time.time() - started, 4),
    }


def execute_calibration(
    baseline_records: list[dict[str, Any]],
    oracle: dict[str, Any],
    answerer: Any,
    arms: Iterable[str] = DEFAULT_ARMS,
    frame_root: str | Path | None = None,
    limit: int | None = None,
    baseline_path: str | None = None,
    oracle_path: str | None = None,
    answerer_label: str = "injected",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run oracle arms against a fixed baseline. Returns (meta_header, result_rows)."""
    arms = tuple(arms)
    if not arms:
        raise ValueError("at least one arm is required")
    unknown = [a for a in arms if a not in DEFAULT_ARMS]
    if unknown:
        raise ValueError(f"unknown arm(s): {unknown}")

    plan = plan_calibration(baseline_records, oracle, frame_root=frame_root, limit=limit,
                            check_images=False)
    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()
    n_considered = 0
    for base in baseline_records:
        if limit is not None and n_considered >= limit:
            break
        n_considered += 1
        key = _identity_key(base.get("video_id"), base.get("sample_idx"))
        group, group_reason = baseline_final_group(base)
        base_correct, score_reason = _baseline_correct(base)
        record: dict[str, Any] = {
            "record_type": "oracle_calibration",
            "video_id": base.get("video_id"),
            "sample_idx": base.get("sample_idx"),
            "question": base.get("question"),
            "question_type": base.get("question_type"),
            "candidates": _norm_candidates(base.get("candidates")),
            "baseline": {
                "group": group,
                "group_reason": group_reason,
                "pred_letter": base.get("pred_letter"),
                "pred_text": base.get("pred_text"),
                "gold_answer": base.get("gold_answer", base.get("gold")),
                "correct": base_correct,
            },
            "oracle_source": None,
            "target_time": None,
            "arms": {},
            "status": "error",
            "errors": [],
            "warnings": [],
        }
        if key is None:
            record["errors"].append({"scope": "sample", "code": "invalid_baseline_identity"})
            rows.append(record)
            continue
        if key in seen_keys:
            record["errors"].append({"scope": "sample", "code": "duplicate_baseline_identity"})
            rows.append(record)
            continue
        seen_keys.add(key)
        if group is None:
            record["errors"].append({"scope": "sample", "code": group_reason})
            rows.append(record)
            continue
        if base_correct is None:
            record["errors"].append({"scope": "sample", "code": score_reason})
            rows.append(record)
            continue
        row = oracle["by_key"].get(key)
        if row is None:
            record["errors"].append({"scope": "sample", "code": "missing_oracle_row"})
            rows.append(record)
            continue
        record["oracle_source"] = row["oracle_source"]
        record["target_time"] = row["target_time"]
        match, reason = _oracle_identity_matches(base, row)
        if not match:
            record["errors"].append({"scope": "sample", "code": f"identity_{reason}"})
            rows.append(record)
            continue
        gold_text = _norm_text(base.get("gold_answer", base.get("gold")))
        if gold_text and any(_norm_text(cap) == gold_text for cap in row["captions"]):
            record["warnings"].append({
                "scope": "sample", "code": "caption_equals_gold_answer",
                "detail": "captions contain the normalized baseline gold answer; "
                          "verify independent authorized source and target_time",
            })
        any_ok = False
        for arm in arms:
            arm_result = _run_arm(answerer, row, arm, frame_root)
            if arm_result.get("status") == "ok":
                any_ok = True
                gold_correct = arm_result["pred_text"] == _norm_text(
                    base.get("gold_answer", base.get("gold")))
                arm_result["correct"] = gold_correct
            else:
                record["errors"].append({
                    "scope": arm,
                    "code": arm_result.get("status", "arm_error"),
                    "detail": arm_result.get("error") or arm_result.get("missing_frames")
                    or arm_result.get("frame_errors"),
                })
            record["arms"][arm] = arm_result
        ok_arms = sum(1 for a in record["arms"].values() if a.get("status") == "ok")
        record["status"] = "ok" if ok_arms == len(arms) else ("partial" if any_ok else "error")
        rows.append(record)

    orphans = sorted(set(oracle["by_key"]) - {
        _identity_key(r.get("video_id"), r.get("sample_idx")) for r in baseline_records})
    for vid, sidx in orphans:
        row = oracle["by_key"][(vid, sidx)]
        rows.append({
            "record_type": "oracle_calibration_orphan",
            "video_id": vid,
            "sample_idx": sidx,
            "question": row["question"],
            "status": "error",
            "errors": [{"scope": "oracle", "code": "oracle_not_in_baseline"}],
        })

    # Explicitly include malformed/invalid/duplicate oracle rows in the output.
    for bad in oracle["invalid"]:
        rows.append({"record_type": "oracle_calibration_invalid_oracle_row",
                     "video_id": bad.get("video_id"), "sample_idx": bad.get("sample_idx"),
                     "status": "error",
                     "errors": [{"scope": "oracle", "code": "invalid_oracle_row",
                                 "detail": bad.get("errors")}]})
    for dup in oracle["duplicates"]:
        rows.append({"record_type": "oracle_calibration_duplicate_oracle_row",
                     "video_id": dup.get("video_id"), "sample_idx": dup.get("sample_idx"),
                     "status": "error",
                     "errors": [{"scope": "oracle", "code": "duplicate_oracle_row"}]})

    meta = {
        "record_type": "oracle_calibration_meta",
        "protocol_notice": PROTOCOL_NOTICE,
        "paper_reference": PAPER_REFERENCE,
        "arms": list(arms),
        "answerer": {"type": answerer_label},
        "baseline": {
            "path": baseline_path,
            "sha256": sha256_file(baseline_path) if baseline_path else None,
            "n_records": len(baseline_records),
            "identity_sha256": identity_sha256(baseline_records),
        },
        "oracle": {
            "path": oracle_path,
            "sha256": sha256_file(oracle_path) if oracle_path else None,
            "n_rows": oracle["n_rows"],
            "n_valid": oracle["n_valid"],
        },
        "plan": {k: plan[k] for k in (
            "fixed_group_sizes", "baseline_group_sizes_full", "groups", "n_errors",
            "error_counts", "n_warnings", "warning_counts", "n_orphan_oracle_rows")},
        "n_result_rows": None,  # filled below
    }
    meta["n_result_rows"] = len(rows)
    return meta, rows


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Retrieval-free caption/frame oracle calibration over fixed baseline "
            "SUFFICIENT/INSUFFICIENT groups. Default is a model-free plan/preflight. "
            "This is a new protocol, not a reproduction of the paper's +1.4/+6.5 values."
        ),
        epilog=(
            "Oracle JSONL fields: sample_idx, video_id, question, candidates, captions, "
            "frame_paths, oracle_source, target_time. Gold/answer fields are rejected."
        ),
    )
    parser.add_argument("--config", help="optional YAML study config; CLI flags override")
    parser.add_argument("--baseline", help="existing REVEAL baseline JSONL (never modified)")
    parser.add_argument("--oracle", help="authorized oracle-evidence JSONL")
    parser.add_argument("--out", help="new calibration result JSONL (required with --execute)")
    parser.add_argument("--plan-out", help="optional path for the plan/preflight JSON")
    parser.add_argument("--frame-root", help="base directory for relative frame_paths")
    parser.add_argument("--arms", default=None,
                        help="comma list: caption_only,caption_frame (default: both)")
    parser.add_argument("--limit", type=int, default=None,
                        help="plan/execute only the first N baseline records (debug)")
    parser.add_argument("--execute", action="store_true",
                        help="actually call the answerer/model; default is plan only")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow replacing an existing --out file (baseline is never replaced)")
    parser.add_argument("--vlm-api-url", default=None, help="OpenAI-compatible VLM endpoint")
    parser.add_argument("--vlm-api-model", default=None, help="served VLM model ID")
    parser.add_argument("--vlm-model-path", default=None,
                        help="local model path (only used with --execute if no API URL)")
    return parser


def _load_study_config(path: str) -> dict[str, Any]:
    import yaml

    with Path(path).open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: study config must be a mapping")
    return cfg


def _cfg_get(cfg: dict[str, Any], dotted: str) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    cfg: dict[str, Any] = {}
    if args.config:
        cfg = _load_study_config(args.config)
    pairs = {
        "baseline": "baseline_results",
        "oracle": "oracle_jsonl",
        "out": "out",
        "plan_out": "plan_out",
        "frame_root": "frame_root",
        "arms": "arms",
        "vlm_api_url": "models.vlm_api_url",
        "vlm_api_model": "models.vlm_api_model",
        "vlm_model_path": "models.vlm_model_path",
    }
    for attr, dotted in pairs.items():
        if getattr(args, attr) is None:
            value = _cfg_get(cfg, dotted)
            if value is not None:
                if attr == "arms" and isinstance(value, (list, tuple)):
                    value = ",".join(str(v) for v in value)
                setattr(args, attr, value)
    if args.limit is None and _cfg_get(cfg, "limit") is not None:
        args.limit = int(_cfg_get(cfg, "limit"))
    return args


def _make_real_answerer(args: argparse.Namespace):
    from src.agents.answerer import Answerer
    from src.clients.vlm_client import VLMClient

    if not args.vlm_api_url and not args.vlm_model_path:
        raise SystemExit("--execute requires --vlm-api-url or --vlm-model-path "
                         "(refusing to guess or load a model)")
    model_path = args.vlm_model_path or args.vlm_api_model or "oracle-calibration-vlm"
    if args.vlm_api_url:
        client = VLMClient(model_path=model_path, api_url=args.vlm_api_url,
                           api_model=args.vlm_api_model)
        label = f"VLMClient(api={args.vlm_api_url}, model={args.vlm_api_model or model_path})"
    else:
        client = VLMClient(model_path=model_path)
        label = f"VLMClient(local={model_path})"
    return Answerer(client), label


def _write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    args = _resolve_args(args)
    if not args.baseline or not args.oracle:
        raise SystemExit("--baseline and --oracle are required (directly or via --config)")
    arms = tuple(a.strip() for a in str(args.arms or ",".join(DEFAULT_ARMS)).split(",") if a.strip())
    unknown = [a for a in arms if a not in DEFAULT_ARMS]
    if unknown:
        raise SystemExit(f"unknown arm(s): {unknown}")

    baseline_raw = read_jsonl(args.baseline)
    oracle = load_oracle_rows(args.oracle)
    baseline_records = baseline_raw["rows"]
    plan = plan_calibration(baseline_records, oracle, frame_root=args.frame_root,
                            limit=args.limit, check_images=True)
    plan["inputs"] = {
        "baseline": {"path": str(Path(args.baseline)), "sha256": sha256_file(args.baseline),
                     "malformed": baseline_raw["malformed"]},
        "oracle": {"path": str(Path(args.oracle)), "sha256": sha256_file(args.oracle),
                   "malformed": oracle["malformed"]},
    }
    plan["arms"] = list(arms)

    if args.plan_out:
        _write_json(args.plan_out, plan)
    if not args.execute:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    if not args.out:
        raise SystemExit("--out is required with --execute")
    out_path = Path(args.out).resolve()
    for protected in (args.baseline, args.oracle):
        if out_path == Path(protected).resolve():
            raise SystemExit("--out must not overwrite the baseline or oracle input")
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} already exists; pass --overwrite to replace it")

    answerer, label = _make_real_answerer(args)
    meta, rows = execute_calibration(
        baseline_records, oracle, answerer, arms=arms, frame_root=args.frame_root,
        limit=args.limit, baseline_path=args.baseline, oracle_path=args.oracle,
        answerer_label=label,
    )
    meta["plan"] = {k: plan[k] for k in (
        "fixed_group_sizes", "baseline_group_sizes_full", "groups", "n_errors",
        "error_counts", "n_warnings", "warning_counts", "n_orphan_oracle_rows")}
    meta["inputs"] = plan["inputs"]
    _write_jsonl(out_path, [meta, *rows])
    ok_rows = sum(1 for r in rows if r.get("record_type") == "oracle_calibration" and r.get("status") == "ok")
    print(json.dumps({
        "mode": "execute",
        "out": str(out_path),
        "n_rows": len(rows),
        "n_fully_ok": ok_rows,
        "fixed_group_sizes": plan["fixed_group_sizes"],
        "answerer": label,
        "protocol_notice": PROTOCOL_NOTICE,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
