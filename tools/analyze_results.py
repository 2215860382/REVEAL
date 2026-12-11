#!/usr/bin/env python3
"""Analyze REVEAL result JSONL files without rerunning models.

This tool is for future analyses of runs that actually exist. It does not
reconstruct, certify, or replace the paper's historical experiments. Every
number is computed from fields present in the supplied JSONL; absent fields are
reported as missing rather than inferred.

Supported inputs
----------------
1. ``summary``: one or more REVEAL evaluation JSONL files produced by
   ``experiments/reveal_27b.py``. The reader skips ``record_type`` header rows
   and uses the record fields written by that harness: ``correct``,
   ``pred_letter``, ``pred_text``, ``gold_answer``, ``question_type``,
   ``trace_iters``, ``elapsed``, ``error``, and ``online_memory``.

2. ``repeats``: explicitly named runs of the same benchmark. The tool never
   infers that files are repeats from their names; each repeat must be passed
   as ``NAME=PATH``. Mean and worst are computed over per-run metrics, so runs
   with different denominators are not silently micro-averaged.

3. ``pairs``: pair-score JSONL from
   ``src/generate_rubric/construct/contrastive_trace/score_pairs.py``. It reads
   ``weak_score`` and ``strong_score`` and reports separation at a fixed
   threshold (default 0.7). It deliberately does not run or report a
   best-threshold sweep; a sweep optimum must not be presented as the paper's
   fixed-threshold result.

Formulas and limits
-------------------
``estimated_llm_calls_formula`` is an estimate, not a measured call count. By
default it uses the appendix formula ``1 cached criterion-selector + 2 calls
per retrieval round + 1 answerer = 2 + 2 * rounds``. The round count is the
length of ``trace_iters``. If that field is absent, the call estimate is not
computed for that record.

``elapsed`` is per-question latency when present. In parallel runs the sum of
these latencies is not end-to-end wall-clock time. GPU-hours and token counts
are not present in the result schema, so this tool does not estimate them.

Repeated-run safety: the same file/inode or byte-identical copy under different
labels is rejected. Runs are aggregated only when they share the same question-ID
set; missing IDs, different sets, or mismatched question content yield an
explicit not-comparable result instead of mean/worst.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Iterable


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def read_jsonl(path: str | Path) -> dict[str, Any]:
    """Read a JSONL file and separate non-record header rows."""
    path = Path(path)
    headers: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    malformed: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                malformed.append({"line": lineno, "error": str(exc)})
                continue
            if not isinstance(value, dict):
                malformed.append({"line": lineno, "error": "JSON value is not an object"})
                continue
            if value.get("record_type"):
                headers.append(value)
            else:
                records.append(value)
    return {"path": str(path), "headers": headers, "records": records, "malformed": malformed}


def _prediction_status(record: dict[str, Any]) -> tuple[bool, bool | None]:
    """Return (is_scorable, correct).

    ``is_scorable`` excludes explicit error rows and rows with no prediction.
    ``correct`` is taken from the harness's boolean when valid; otherwise it is
    recomputed from ``pred_text`` and the gold answer. Missing values stay
    ``None``.
    """
    error = record.get("error")
    if isinstance(error, str) and error.strip():
        return False, None

    pred_letter = record.get("pred_letter")
    pred_text = record.get("pred_text")
    has_prediction = bool(str(pred_letter or "").strip()) or bool(str(pred_text or "").strip())
    if not has_prediction:
        return False, None

    correct = record.get("correct")
    if isinstance(correct, bool):
        return True, correct

    gold = record.get("gold_answer", record.get("gold"))
    if gold is not None and pred_text is not None:
        return True, str(pred_text) == str(gold)
    return False, None


def _iteration_rounds(record: dict[str, Any]) -> tuple[bool, int | None]:
    if "trace_iters" not in record or record.get("trace_iters") is None:
        return False, None
    trace = record.get("trace_iters")
    if not isinstance(trace, list):
        return False, None
    return True, len(trace)


def _final_verdict(record: dict[str, Any]) -> str | None:
    trace = record.get("trace_iters")
    if not isinstance(trace, list) or not trace:
        return None
    last = trace[-1]
    if not isinstance(last, dict):
        return None
    label = last.get("verdict")
    return str(label) if label is not None and str(label).strip() else None


def _active_criteria_count(record: dict[str, Any]) -> int | None:
    """Count distinct criterion names in the final per-option rubric scores."""
    trace = record.get("trace_iters")
    if not isinstance(trace, list) or not trace:
        return None
    scores = trace[-1].get("rubric_criteria_scores") if isinstance(trace[-1], dict) else None
    if not isinstance(scores, dict):
        return None
    names: set[str] = set()
    for option_scores in scores.values():
        if isinstance(option_scores, dict):
            names.update(str(name) for name in option_scores)
    return len(names)


def _rate(numerator: int, denominator: int) -> float | None:
    return (numerator / denominator) if denominator else None


def _sample_key(record: dict[str, Any]) -> str | None:
    if "sample_idx" not in record or record.get("sample_idx") is None:
        return None
    value = record.get("sample_idx")
    try:
        return str(int(value))
    except (TypeError, ValueError):
        text = str(value).strip()
        return text or None


def _deduplicate_records(
    records: list[dict[str, Any]],
    policy: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resolve duplicate sample_idx values without silently double-counting."""
    if policy not in {"error", "first", "last", "drop"}:
        raise ValueError("duplicate policy must be one of: error, first, last, drop")
    keys = [_sample_key(record) for record in records]
    counts = Counter(key for key in keys if key is not None)
    duplicates = sorted(key for key, count in counts.items() if count > 1)
    duplicate_records = sum(counts[key] for key in duplicates)

    if duplicates and policy == "error":
        shown = ", ".join(duplicates[:10])
        suffix = "" if len(duplicates) <= 10 else f" (+{len(duplicates) - 10} more)"
        raise ValueError(
            "duplicate sample_idx values would be double-counted: "
            f"{shown}{suffix}; inspect the JSONL, then use --duplicates first|last|drop"
        )

    selected: list[dict[str, Any]] = []
    if policy == "drop":
        for record, key in zip(records, keys):
            if key is None or counts[key] == 1:
                selected.append(record)
    elif policy == "last":
        last_index = {}
        for index, key in enumerate(keys):
            if key is not None:
                last_index[key] = index
        for index, (record, key) in enumerate(zip(records, keys)):
            if key is None or last_index[key] == index:
                selected.append(record)
    else:  # first
        seen: set[str] = set()
        for record, key in zip(records, keys):
            if key is None or key not in seen:
                selected.append(record)
            if key is not None:
                seen.add(key)

    return selected, {
        "policy": policy,
        "sample_idx_values": duplicates,
        "duplicate_index_count": len(duplicates),
        "records_in_duplicate_groups": duplicate_records,
        "excluded_records": len(records) - len(selected),
    }


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _question_identity(record: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return (ID identity, content identity) for one record.

    ``uid``/``question_id`` is preferred; the current harness's ``sample_idx`` is
    the fallback. Without any of them, the identity is unknown.
    """
    qid = record.get("uid", record.get("question_id", record.get("sample_idx")))
    if qid is None or not str(qid).strip():
        return None, None
    video_id = str(record.get("video_id") or "")
    identifier = json.dumps([video_id, str(qid)], ensure_ascii=False, separators=(",", ":"))
    question = record.get("question")
    candidates = record.get("candidates")
    if question is None and candidates is None:
        return identifier, None
    content = json.dumps([video_id, str(qid), question, candidates],
                         ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return identifier, _sha256_text(content)


def _question_identity_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    identifiers: list[str] = []
    contents: list[str | None] = []
    missing_ids = 0
    for record in records:
        identifier, content = _question_identity(record)
        if identifier is None:
            missing_ids += 1
        else:
            identifiers.append(identifier)
            contents.append(content)
    content_available = sum(1 for value in contents if value is not None)
    return {
        "available_ids": len(identifiers),
        "missing_ids": missing_ids,
        "unique_ids": len(set(identifiers)),
        "ids_sha256": _sha256_text("\n".join(sorted(identifiers))) if identifiers else None,
        "content_available": content_available,
        "content_sha256": (
            _sha256_text("\n".join(sorted(value for value in contents if value)))
            if content_available and content_available == len(contents) else None
        ),
    }


def summarize_records(
    label: str,
    path: str | Path,
    *,
    calls_base: int = 2,
    calls_per_round: int = 2,
    duplicate_policy: str = "error",
) -> dict[str, Any]:
    """Compute a summary for one evaluation JSONL file."""
    loaded = read_jsonl(path)
    raw_records = loaded["records"]
    records, duplicate_info = _deduplicate_records(raw_records, duplicate_policy)
    headers = loaded["headers"]

    n_records = len(records)
    n_errors = 0
    n_scored = 0
    n_correct_all = 0
    n_correct_scored = 0
    n_correct_known = 0
    n_missing_prediction = 0
    n_missing_correct = 0
    n_iter_available = 0
    n_iter_missing = 0
    iteration_distribution: Counter[int] = Counter()
    call_estimates: list[float] = []
    elapsed_values: list[float] = []
    verdict_counts: Counter[str] = Counter()
    verdict_correct: Counter[str] = Counter()
    active_counts: list[int] = []
    field_presence: Counter[str] = Counter()

    by_type: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "scored": 0, "correct_all": 0, "correct_scored": 0,
                 "correct_known": 0, "errors": 0, "missing_prediction": 0,
                 "missing_trace": 0}
    )

    for record in records:
        for key in record:
            field_presence[key] += 1

        qtype = str(record.get("question_type") or "(missing question_type)")
        bucket = by_type[qtype]
        bucket["n"] += 1

        is_error = isinstance(record.get("error"), str) and bool(record["error"].strip())
        if is_error:
            n_errors += 1
            bucket["errors"] += 1

        pred_letter = record.get("pred_letter")
        pred_text = record.get("pred_text")
        has_prediction = bool(str(pred_letter or "").strip()) or bool(str(pred_text or "").strip())
        if not is_error and not has_prediction:
            n_missing_prediction += 1
            bucket["missing_prediction"] += 1

        scorable, correct = _prediction_status(record)
        if correct is not None:
            n_correct_known += 1
            bucket["correct_known"] += 1
        if scorable and correct is not None:
            n_scored += 1
            bucket["scored"] += 1
            if correct:
                n_correct_scored += 1
                bucket["correct_scored"] += 1
        elif not is_error and correct is None:
            n_missing_correct += 1

        # For the run-level denominator, every loaded question counts and an
        # explicit error/missing prediction contributes 0 correct, mirroring
        # the harness's own reporting. The scored-only rate is reported too.
        if correct is True:
            n_correct_all += 1
            bucket["correct_all"] += 1

        iter_present, rounds = _iteration_rounds(record)
        if iter_present and rounds is not None:
            n_iter_available += 1
            iteration_distribution[rounds] += 1
            call_estimates.append(float(calls_base + calls_per_round * rounds))
            active = _active_criteria_count(record)
            if active is not None:
                active_counts.append(active)
        else:
            n_iter_missing += 1
            bucket["missing_trace"] += 1

        elapsed = record.get("elapsed")
        if _is_number(elapsed):
            elapsed_values.append(float(elapsed))

        verdict = _final_verdict(record)
        if verdict is not None:
            verdict_counts[verdict] += 1
            if correct is True:
                verdict_correct[verdict] += 1

    type_summary: dict[str, dict[str, Any]] = {}
    for qtype in sorted(by_type):
        item = by_type[qtype]
        type_summary[qtype] = {
            **item,
            "accuracy_all": (_rate(item["correct_all"], item["n"])
                             if item["correct_known"] else None),
            "accuracy_scored": _rate(item["correct_scored"], item["scored"]),
        }

    missing_fields = []
    if n_records and "question_type" not in field_presence:
        missing_fields.append("question_type")
    if n_records and not ({"correct"} & set(field_presence)
                          or ({"pred_text", "gold_answer"} <= set(field_presence))):
        missing_fields.append("correct_or_pred_text+gold_answer")
    if n_records and "trace_iters" not in field_presence:
        missing_fields.append("trace_iters")
    if n_records and "elapsed" not in field_presence:
        missing_fields.append("elapsed")

    warnings: list[str] = []
    if duplicate_info["excluded_records"]:
        warnings.append(
            f"{duplicate_info['excluded_records']} duplicate sample_idx record(s) excluded "
            f"using policy={duplicate_info['policy']}"
        )
    if loaded["malformed"]:
        warnings.append(f"{len(loaded['malformed'])} malformed JSONL line(s) skipped")
    if n_errors:
        warnings.append(f"{n_errors} explicit error record(s) counted as incorrect in accuracy_all")
    if n_records == 0:
        warnings.append("no result records found")
    if n_iter_missing and n_iter_available:
        warnings.append(f"{n_iter_missing} record(s) lack a trace_iters list; call estimate excludes them")
    if n_records and not elapsed_values:
        warnings.append("elapsed field absent or non-numeric; per-question latency not reported")
    if n_records and not call_estimates:
        warnings.append("no usable trace_iters; estimated call count not reported")
    if n_records and not n_correct_known:
        warnings.append("no correct/pred_text+gold correctness signal; accuracy not reported")

    header = headers[0] if headers else {}
    return {
        "label": label,
        "path": str(path),
        "header": {
            "benchmark": header.get("benchmark"),
            "pipeline": header.get("pipeline"),
            "metadata_path": header.get("metadata_path"),
        },
        "n_records": n_records,
        "n_records_raw": len(raw_records),
        "n_headers": len(headers),
        "duplicate_sample_idx": duplicate_info,
        "question_identity": _question_identity_summary(records),
        "n_errors": n_errors,
        "n_scored": n_scored,
        "n_missing_prediction": n_missing_prediction,
        "n_missing_correct": n_missing_correct,
        "n_correct_all": n_correct_all,
        "n_correct_scored": n_correct_scored,
        "n_correct_known": n_correct_known,
        "accuracy_all": _rate(n_correct_all, n_records) if n_correct_known else None,
        "accuracy_scored": _rate(n_correct_scored, n_scored),
        "by_question_type": type_summary,
        "iterations": {
            "available": n_iter_available,
            "missing": n_iter_missing,
            "distribution": {str(k): iteration_distribution[k] for k in sorted(iteration_distribution)},
            "mean_rounds": (statistics.fmean(iteration_distribution.elements())
                            if n_iter_available else None),
        },
        "estimated_llm_calls_formula": {
            "kind": "formula_estimate_not_measured",
            "formula": f"{calls_base} + {calls_per_round} * rounds",
            "n_records": len(call_estimates),
            "mean_per_question": statistics.fmean(call_estimates) if call_estimates else None,
            "total": sum(call_estimates) if call_estimates else None,
        },
        "active_criteria": {
            "n_records": len(active_counts),
            "mean": statistics.fmean(active_counts) if active_counts else None,
            "min": min(active_counts) if active_counts else None,
            "max": max(active_counts) if active_counts else None,
        },
        "final_verdicts": {
            label_: {
                "n": count,
                "correct": verdict_correct.get(label_, 0),
                "accuracy_all": _rate(verdict_correct.get(label_, 0), count),
            }
            for label_, count in sorted(verdict_counts.items())
        },
        "per_question_elapsed_seconds": {
            "available": len(elapsed_values),
            "missing": n_records - len(elapsed_values),
            "mean": statistics.fmean(elapsed_values) if elapsed_values else None,
            "sum_of_per_question_latencies": sum(elapsed_values) if elapsed_values else None,
            "note": ("Per-question elapsed latency. With parallel workers this sum is "
                     "not end-to-end wall-clock time; no GPU-hours are inferred."),
        },
        "field_presence": dict(sorted(field_presence.items())),
        "missing_fields": missing_fields,
        "malformed_lines": loaded["malformed"],
        "warnings": warnings,
    }


def _mean_or_none(values: Iterable[float]) -> float | None:
    values = list(values)
    return statistics.fmean(values) if values else None


def _worst_or_none(values: Iterable[float]) -> float | None:
    values = list(values)
    return min(values) if values else None


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_file_identity(path: str | Path) -> tuple[tuple[int, int] | str, str]:
    p = Path(path)
    try:
        stat = p.stat()
        inode_identity: tuple[int, int] | str = (stat.st_dev, stat.st_ino)
    except OSError:
        inode_identity = f"path:{p.resolve()}"
    return inode_identity, _file_sha256(p)


def _question_set_comparability(summaries: list[dict[str, Any]]) -> tuple[bool, str, list[str]]:
    warnings: list[str] = []
    identities = [summary["question_identity"] for summary in summaries]
    missing = sum(item["missing_ids"] for item in identities)
    if missing:
        warnings.append(
            f"{missing} record(s) lack uid/question_id/sample_idx; cannot claim the runs contain "
            "the same samples"
        )
        return False, "missing_question_ids", warnings

    id_hashes = {item["ids_sha256"] for item in identities if item["ids_sha256"]}
    if len(id_hashes) != 1:
        warnings.append("runs have different question-ID sets; mean/worst are not aggregated")
        return False, "different_question_sets", warnings

    content_hashes = {item["content_sha256"] for item in identities if item["content_sha256"]}
    complete_content = all(
        item["content_available"] == summary["n_records"]
        for item, summary in zip(identities, summaries)
    )
    if complete_content and len(content_hashes) > 1:
        warnings.append(
            "question IDs match but question/options content hashes differ; "
            "mean/worst are not aggregated"
        )
        return False, "question_content_mismatch", warnings
    if not complete_content:
        warnings.append(
            "question/options content hash is incomplete; comparability is established by "
            "question IDs only"
        )
    return True, "same_question_ids", warnings


def summarize_repeats(
    runs: list[tuple[str, str | Path]],
    *,
    benchmark: str | None = None,
    calls_base: int = 2,
    calls_per_round: int = 2,
    duplicate_policy: str = "error",
) -> dict[str, Any]:
    """Summarize explicitly named repeated runs; never infer repetition."""
    labels = [label for label, _ in runs]
    if len(set(labels)) != len(labels):
        raise ValueError("repeat run labels must be unique")

    seen_inodes: dict[tuple[int, int] | str, str] = {}
    seen_content: dict[str, str] = {}
    for label, path in runs:
        inode_identity, content_identity = _run_file_identity(path)
        if inode_identity in seen_inodes:
            raise ValueError(
                f"repeat labels {seen_inodes[inode_identity]!r} and {label!r} point to the same file"
            )
        if content_identity in seen_content:
            raise ValueError(
                f"repeat labels {seen_content[content_identity]!r} and {label!r} have identical "
                "file content; the same run cannot be counted as a repeated run"
            )
        seen_inodes[inode_identity] = label
        seen_content[content_identity] = label

    summaries = [summarize_records(label, path, calls_base=calls_base,
                                   calls_per_round=calls_per_round,
                                   duplicate_policy=duplicate_policy)
                 for label, path in runs]
    comparable, comparability_reason, identity_warnings = _question_set_comparability(summaries)

    if comparable:
        all_acc = [s["accuracy_all"] for s in summaries if s["accuracy_all"] is not None]
        scored_acc = [s["accuracy_scored"] for s in summaries if s["accuracy_scored"] is not None]
        type_values: dict[str, list[float]] = defaultdict(list)
        for summary in summaries:
            for qtype, metrics in summary["by_question_type"].items():
                if metrics["accuracy_all"] is not None:
                    type_values[qtype].append(metrics["accuracy_all"])
        by_type = {
            qtype: {
                "n_runs": len(values),
                "mean_accuracy_all": _mean_or_none(values),
                "worst_accuracy_all": _worst_or_none(values),
            }
            for qtype, values in sorted(type_values.items())
        }
    else:
        all_acc, scored_acc, by_type = [], [], {}

    return {
        "benchmark_label": benchmark,
        "kind": "explicit_run_group_not_inferred",
        "n_runs": len(summaries),
        "comparable": comparable,
        "comparability_reason": comparability_reason,
        "question_set_identity": {
            "id_fields": ["uid", "question_id", "sample_idx"],
            "runs": [summary["question_identity"] for summary in summaries],
        },
        "warnings": identity_warnings,
        "runs": summaries,
        "accuracy_all": {
            "n_runs": len(summaries),
            "aggregated": comparable,
            "mean": _mean_or_none(all_acc),
            "worst": _worst_or_none(all_acc),
            "best": max(all_acc) if all_acc else None,
        },
        "accuracy_scored": {
            "n_runs": len(summaries),
            "aggregated": comparable,
            "mean": _mean_or_none(scored_acc),
            "worst": _worst_or_none(scored_acc),
            "best": max(scored_acc) if scored_acc else None,
        },
        "by_question_type": by_type,
        "note": ("Run-level metrics are averaged only after every run shares the same question-ID "
                 "set. Question sets are never pooled. Same-file/same-content runs are rejected as "
                 "duplicates; only explicitly supplied NAME=PATH entries are considered."),
    }


def _score_pair_status(row: dict[str, Any], tau: float) -> tuple[bool, bool, bool, bool]:
    weak = row.get("weak_score")
    strong = row.get("strong_score")
    if not (_is_number(weak) and _is_number(strong)):
        return False, False, False, False
    weak = float(weak)
    strong = float(strong)
    strong_accept = strong >= tau
    weak_reject = weak < tau
    return True, strong_accept, weak_reject, strong_accept and weak_reject


def summarize_pairs(
    label: str,
    path: str | Path,
    *,
    tau: float = 0.7,
) -> dict[str, Any]:
    """Compute pair separation at a fixed threshold; no sweep is performed."""
    loaded = read_jsonl(path)
    rows = loaded["records"]
    n_valid = 0
    n_missing = 0
    n_separated = 0
    n_strong_accept = 0
    n_weak_reject = 0
    by_type: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "valid": 0, "missing": 0, "separated": 0,
                 "strong_accept": 0, "weak_reject": 0}
    )

    for row in rows:
        qtype = str(row.get("question_type") or "(missing question_type)")
        bucket = by_type[qtype]
        bucket["n"] += 1
        valid, strong_accept, weak_reject, separated = _score_pair_status(row, tau)
        if not valid:
            n_missing += 1
            bucket["missing"] += 1
            continue
        n_valid += 1
        bucket["valid"] += 1
        if strong_accept:
            n_strong_accept += 1
            bucket["strong_accept"] += 1
        if weak_reject:
            n_weak_reject += 1
            bucket["weak_reject"] += 1
        if separated:
            n_separated += 1
            bucket["separated"] += 1

    type_summary: dict[str, dict[str, Any]] = {}
    for qtype in sorted(by_type):
        item = by_type[qtype]
        type_summary[qtype] = {
            **item,
            "separation_rate": _rate(item["separated"], item["valid"]),
            "strong_accept_rate": _rate(item["strong_accept"], item["valid"]),
            "weak_reject_rate": _rate(item["weak_reject"], item["valid"]),
        }

    warnings: list[str] = []
    if loaded["malformed"]:
        warnings.append(f"{len(loaded['malformed'])} malformed JSONL line(s) skipped")
    if n_missing:
        warnings.append(f"{n_missing} pair(s) lack numeric weak_score/strong_score")
    if len(rows) == 0:
        warnings.append("no pair records found")

    return {
        "label": label,
        "path": str(path),
        "threshold": tau,
        "threshold_source": "fixed_cli_default_0.7_no_sweep",
        "separation_definition": "strong_score >= tau and weak_score < tau",
        "n_pairs": len(rows),
        "n_valid": n_valid,
        "n_missing_scores": n_missing,
        "n_separated": n_separated,
        "separation_rate": _rate(n_separated, n_valid),
        "strong_accept_rate": _rate(n_strong_accept, n_valid),
        "weak_reject_rate": _rate(n_weak_reject, n_valid),
        "by_question_type": type_summary,
        "malformed_lines": loaded["malformed"],
        "warnings": warnings,
        "note": ("Fixed-threshold analysis only. This is not the offline best-threshold "
                 "sweep printed by score_pairs.py and must not be reported as such."),
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "MISSING"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _print_summary(summary: dict[str, Any]) -> None:
    print(f"== {summary['label']} ==")
    print(f"path: {summary['path']}")
    print(f"records: {summary['n_records']}  errors: {summary['n_errors']}  "
          f"scored: {summary['n_scored']}  missing_prediction: {summary['n_missing_prediction']}")
    print(f"accuracy_all: {_fmt(summary['accuracy_all'])}  "
          f"accuracy_scored: {_fmt(summary['accuracy_scored'])}")
    print("by question_type (actual observed values):")
    for qtype, metrics in summary["by_question_type"].items():
        print(f"  {qtype}: n={metrics['n']} acc_all={_fmt(metrics['accuracy_all'])} "
              f"acc_scored={_fmt(metrics['accuracy_scored'])} errors={metrics['errors']} "
              f"missing_trace={metrics['missing_trace']}")
    iterations = summary["iterations"]
    print(f"iterations: available={iterations['available']} missing={iterations['missing']} "
          f"distribution={iterations['distribution']} mean_rounds={_fmt(iterations['mean_rounds'], 3)}")
    calls = summary["estimated_llm_calls_formula"]
    print(f"estimated LLM calls/Q (formula {calls['formula']}; not measured): "
          f"mean={_fmt(calls['mean_per_question'], 3)} over={calls['n_records']}")
    active = summary["active_criteria"]
    print(f"active criteria from final rubric scores: mean={_fmt(active['mean'], 3)} "
          f"over={active['n_records']} (range {_fmt(active['min'])}..{_fmt(active['max'])})")
    elapsed = summary["per_question_elapsed_seconds"]
    print(f"per-question elapsed seconds: mean={_fmt(elapsed['mean'], 2)} "
          f"sum_of_latencies={_fmt(elapsed['sum_of_per_question_latencies'], 2)} "
          f"available={elapsed['available']} (not end-to-end wall-clock)")
    if summary["final_verdicts"]:
        print("final verdict groups:")
        for verdict, metrics in summary["final_verdicts"].items():
            print(f"  {verdict}: n={metrics['n']} accuracy_all={_fmt(metrics['accuracy_all'])}")
    duplicate = summary["duplicate_sample_idx"]
    if duplicate["duplicate_index_count"]:
        print(f"duplicate sample_idx: {duplicate['duplicate_index_count']} value(s), "
              f"policy={duplicate['policy']}, excluded={duplicate['excluded_records']}")
    if summary["missing_fields"]:
        print(f"missing fields: {', '.join(summary['missing_fields'])}")
    for warning in summary["warnings"]:
        print(f"warning: {warning}")
    print()


def _print_repeats(report: dict[str, Any]) -> None:
    print(f"== explicit repeats: {report['benchmark_label'] or '(no benchmark label)'} ==")
    print(f"comparable={report['comparable']} reason={report['comparability_reason']}")
    for summary in report["runs"]:
        print(f"  {summary['label']}: n={summary['n_records']} "
              f"acc_all={_fmt(summary['accuracy_all'])} "
              f"acc_scored={_fmt(summary['accuracy_scored'])}")
    for key in ("accuracy_all", "accuracy_scored"):
        metrics = report[key]
        print(f"{key}: n_runs={metrics['n_runs']} mean={_fmt(metrics['mean'])} "
              f"worst={_fmt(metrics['worst'])} best={_fmt(metrics['best'])}")
    for warning in report["warnings"]:
        print(f"warning: {warning}")
    if report["by_question_type"]:
        print("by question_type (mean / worst over runs where the type is present):")
        for qtype, metrics in report["by_question_type"].items():
            print(f"  {qtype}: n_runs={metrics['n_runs']} "
                  f"mean={_fmt(metrics['mean_accuracy_all'])} "
                  f"worst={_fmt(metrics['worst_accuracy_all'])}")
    print(f"note: {report['note']}\n")


def _print_pairs(report: dict[str, Any]) -> None:
    print(f"== pairs: {report['label']} ==")
    print(f"path: {report['path']}")
    print(f"tau={report['threshold']} ({report['threshold_source']})")
    print(f"pairs={report['n_pairs']} valid={report['n_valid']} missing_scores={report['n_missing_scores']}")
    print(f"separation_rate={_fmt(report['separation_rate'])} "
          f"strong_accept_rate={_fmt(report['strong_accept_rate'])} "
          f"weak_reject_rate={_fmt(report['weak_reject_rate'])}")
    if report["by_question_type"]:
        print("by question_type:")
        for qtype, metrics in report["by_question_type"].items():
            print(f"  {qtype}: n={metrics['n']} valid={metrics['valid']} "
                  f"separation={_fmt(metrics['separation_rate'])}")
    for warning in report["warnings"]:
        print(f"warning: {warning}")
    print(f"note: {report['note']}\n")


def _parse_run_arg(value: str) -> tuple[str, str]:
    if "=" in value:
        label, path = value.split("=", 1)
        label, path = label.strip(), path.strip()
        if not label or not path:
            raise argparse.ArgumentTypeError("run must be NAME=PATH or PATH")
        return label, path
    path = value.strip()
    return Path(path).stem, path


def _write_json(path: str | Path | None, payload: Any) -> None:
    if not path:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    summary = sub.add_parser("summary", help="summarize one or more result JSONL files")
    summary.add_argument("runs", nargs="+", help="result JSONL path(s), or NAME=PATH")
    summary.add_argument("--calls-base", type=int, default=2,
                         help="formula constant for cached criterion selector + answerer (default 2)")
    summary.add_argument("--calls-per-round", type=int, default=2,
                         help="formula calls per retrieval round (default 2)")
    summary.add_argument("--duplicates", choices=("error", "first", "last", "drop"),
                         default="error",
                         help="duplicate sample_idx policy (default: error)")
    summary.add_argument("--json-out", type=Path)

    repeats = sub.add_parser("repeats", help="mean/worst over explicitly named repeat runs")
    repeats.add_argument("--benchmark", default=None, help="label for this explicit repeat group")
    repeats.add_argument("--run", dest="runs", action="append", required=True,
                         metavar="NAME=PATH", help="repeat run; repeat this flag for each explicit run")
    repeats.add_argument("--calls-base", type=int, default=2)
    repeats.add_argument("--calls-per-round", type=int, default=2)
    repeats.add_argument("--duplicates", choices=("error", "first", "last", "drop"),
                         default="error",
                         help="duplicate sample_idx policy per run (default: error)")
    repeats.add_argument("--json-out", type=Path)

    pairs = sub.add_parser("pairs", help="fixed-threshold pair-separation analysis")
    pairs.add_argument("scores", nargs="+", help="pair-score JSONL path(s), or NAME=PATH")
    pairs.add_argument("--tau", type=float, default=0.7,
                       help="fixed sufficiency threshold (default 0.7; no sweep)")
    pairs.add_argument("--json-out", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "summary":
            reports = [summarize_records(label, path,
                                         calls_base=args.calls_base,
                                         calls_per_round=args.calls_per_round,
                                         duplicate_policy=args.duplicates)
                       for label, path in (_parse_run_arg(value) for value in args.runs)]
            for report in reports:
                _print_summary(report)
            payload: Any = reports[0] if len(reports) == 1 else reports
            _write_json(args.json_out, payload)
            return 0

        if args.command == "repeats":
            runs = [_parse_run_arg(value) for value in args.runs]
            report = summarize_repeats(runs, benchmark=args.benchmark,
                                       calls_base=args.calls_base,
                                       calls_per_round=args.calls_per_round,
                                       duplicate_policy=args.duplicates)
            _print_repeats(report)
            _write_json(args.json_out, report)
            return 0

        if args.command == "pairs":
            if not (0.0 <= args.tau <= 1.0):
                parser.error("--tau must be in [0, 1]")
            reports = [summarize_pairs(label, path, tau=args.tau)
                       for label, path in (_parse_run_arg(value) for value in args.scores)]
            for report in reports:
                _print_pairs(report)
            _write_json(args.json_out, reports[0] if len(reports) == 1 else reports)
            return 0
    except (OSError, ValueError) as exc:
        print(f"analyze_results.py: {exc}", file=sys.stderr)
        return 2
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
