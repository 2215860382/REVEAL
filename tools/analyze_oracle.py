#!/usr/bin/env python3
"""Analyze retrieval-free oracle-calibration results without rerunning models.

Reads the JSONL produced by ``experiments/oracle_calibration.py`` and reports, per
fixed baseline verdict group and arm:

  * the fixed baseline group size;
  * baseline and oracle accuracy on the *same paired identities*;
  * the paired delta (oracle minus baseline);
  * missing/failed records with explicit counts (never a silently reduced
    denominator);
  * whether the result file's baseline identity hash, group assignment and
    question/candidate identity still match the supplied baseline.

The delta is emitted only for pairs verified against one baseline record. If the
baseline hash/set/identity or the stored group disagrees, the report marks the
comparison invalid and does not present it as a paired result. This tool does not
reproduce the paper's +1.4/+6.5 values and labels every such number tentative.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable

# Checked inside oracle arm records. ``correct`` is intentionally absent: it is a
# scoring flag, not an input. A gold answer leaking into the arm inputs is the risk.
FORBIDDEN_GOLD_KEYS = {
    "answer", "answers", "gold", "gold_answer", "gold_caption", "gold_captions",
    "correct_answer", "correct_choice", "correct_option", "label",
}
PROTOCOL_NOTICE = (
    "New retrieval-free oracle-calibration protocol; paired deltas are protocol "
    "outputs, not a reproduction of the paper's +1.4/+6.5 caption+frame values. "
    "Caption text equal to the baseline gold answer is a warning/risk, not proof "
    "of leakage; independent oracle_source/target_time/provenance checks remain "
    "required."
)


def _norm_text(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def _norm_candidates(value: Any) -> list[str] | None:
    if not isinstance(value, (list, tuple)):
        return None
    out = [_norm_text(item) for item in value]
    if not out or any(not item for item in out):
        return None
    return out


def _key(record: dict[str, Any]) -> tuple[str, int] | None:
    sample_idx = record.get("sample_idx")
    if isinstance(sample_idx, bool) or not isinstance(sample_idx, int):
        return None
    video_id = str(record.get("video_id") or "").strip()
    if not video_id:
        return None
    return video_id, sample_idx


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identity_sha256(records: Iterable[dict[str, Any]]) -> str:
    items = [[str(r.get("video_id", "")), r.get("sample_idx"),
              _norm_text(r.get("question")), _norm_candidates(r.get("candidates"))]
             for r in records]
    payload = json.dumps(sorted(items, key=lambda x: json.dumps(x, sort_keys=True)),
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_jsonl(path: str | Path) -> dict[str, Any]:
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
                malformed.append({"line": lineno, "error": "not an object"})
                continue
            if value.get("record_type") == "oracle_calibration_meta":
                headers.append(value)
            else:
                records.append(value)
    return {"path": str(path), "headers": headers, "records": records, "malformed": malformed}


def final_group(record: dict[str, Any]) -> str | None:
    if isinstance(record.get("error"), str) and record["error"].strip():
        return None
    if record.get("record_type") or not isinstance(record.get("trace_iters"), list):
        return None
    trace = record["trace_iters"]
    if not trace or not isinstance(trace[-1], dict):
        return None
    raw = str(trace[-1].get("verdict") or "").strip().upper()
    if raw in {"SUFFICIENT", "FULLY_SUFFICIENT", "ANSWER_SUFFICIENT"}:
        return "SUFFICIENT"
    if raw in {"INSUFFICIENT", "PARTIAL", "NOT_SUFFICIENT"}:
        return "INSUFFICIENT"
    return None


def baseline_correct(record: dict[str, Any]) -> bool | None:
    if isinstance(record.get("error"), str) and record["error"].strip():
        return None
    gold = record.get("gold_answer", record.get("gold"))
    if gold is None or not _norm_text(gold):
        return None
    pred_text = _norm_text(record.get("pred_text"))
    if not pred_text and record.get("pred_letter"):
        cands = _norm_candidates(record.get("candidates"))
        letter = str(record["pred_letter"]).strip().upper()[:1]
        if cands and "A" <= letter <= chr(ord("A") + len(cands) - 1):
            pred_text = cands[ord(letter) - ord("A")]
    if not pred_text:
        return None
    return pred_text == _norm_text(gold)


def _has_gold_key(value: Any, path: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key in FORBIDDEN_GOLD_KEYS and path not in {"baseline"}:
                hits.append(f"{path}.{key}".lstrip("."))
            hits.extend(_has_gold_key(child, f"{path}.{key}".lstrip(".")))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            hits.extend(_has_gold_key(child, f"{path}[{index}]"))
    return hits


def _accuracy(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [r[field] for r in rows if isinstance(r.get(field), bool)]
    if not values:
        return None
    return sum(1 for v in values if v) / len(values)


def _pct(value: float | None) -> str | None:
    return None if value is None else round(100.0 * value, 3)


def analyze(results_path: str | Path, baseline_path: str | Path | None = None) -> dict[str, Any]:
    results = read_jsonl(results_path)
    meta = next((h for h in results["headers"] if h.get("record_type") == "oracle_calibration_meta"), None)
    data = [r for r in results["records"] if r.get("record_type") == "oracle_calibration"]
    non_data = [r for r in results["records"] if r.get("record_type") != "oracle_calibration"]

    meta_baseline = (meta or {}).get("baseline", {}) if isinstance(meta, dict) else {}
    meta_oracle = (meta or {}).get("oracle", {}) if isinstance(meta, dict) else {}
    arms = list((meta or {}).get("arms") or ["caption_only", "caption_frame"])

    validation: dict[str, Any] = {
        "meta_present": meta is not None,
        "baseline_hash_match": None,
        "identity_hash_match": None,
        "oracle_independent_path": None,
        "group_mismatches": [],
        "identity_mismatches": [],
        "duplicate_result_keys": [],
        "duplicate_baseline_keys": [],
        "unmatched_result_keys": [],
        "input_independence_failures": [],
        "subset_of_baseline": None,
        "comparable": False,
        "warnings": [],
    }
    baseline_index: dict[tuple[str, int], dict[str, Any]] = {}
    baseline_records: list[dict[str, Any]] = []
    if baseline_path:
        base = read_jsonl(baseline_path)
        baseline_records = base["records"]
        validation["baseline_hash_match"] = (
            meta_baseline.get("sha256") == sha256_file(baseline_path))
        seen_base: set[tuple[str, int]] = set()
        for rec in baseline_records:
            key = _key(rec)
            if key is None:
                continue
            if key in seen_base:
                validation["duplicate_baseline_keys"].append(
                    {"video_id": key[0], "sample_idx": key[1]})
            seen_base.add(key)
            baseline_index[key] = rec
        validation["subset_of_baseline"] = len(data) <= len(baseline_records)
    else:
        validation["warnings"].append(
            "no --baseline supplied: group correspondence and full-set identity cannot be "
            "independently verified; results-internal baseline fields are used")

    if meta_baseline.get("path") and meta_oracle.get("path"):
        validation["oracle_independent_path"] = Path(meta_baseline["path"]).resolve() != Path(
            meta_oracle["path"]).resolve()

    seen: set[tuple[str, int]] = set()
    for rec in data:
        key = _key(rec)
        if key is None:
            validation["identity_mismatches"].append({"key": None, "reason": "invalid_result_identity"})
            continue
        if key in seen:
            validation["duplicate_result_keys"].append({"video_id": key[0], "sample_idx": key[1]})
        seen.add(key)
        if not rec.get("oracle_source") or rec.get("target_time") is None:
            validation["input_independence_failures"].append({
                "video_id": key[0], "sample_idx": key[1],
                "reason": "missing_oracle_source_or_target_time",
            })
        gold_hits = _has_gold_key(rec.get("arms") or {}, "arms")
        if gold_hits:
            validation["input_independence_failures"].append({
                "video_id": key[0], "sample_idx": key[1],
                "reason": "gold_like_field_in_oracle_arm", "fields": gold_hits,
            })
        if key not in baseline_index and baseline_path:
            validation["unmatched_result_keys"].append({"video_id": key[0], "sample_idx": key[1]})
            continue
        if baseline_path:
            base_rec = baseline_index.get(key)
            if base_rec is None:
                continue
            expected_group = final_group(base_rec)
            stored_group = (rec.get("baseline") or {}).get("group")
            if expected_group != stored_group:
                validation["group_mismatches"].append({
                    "video_id": key[0], "sample_idx": key[1],
                    "expected": expected_group, "stored": stored_group,
                })
            if (_norm_text(base_rec.get("question")) != _norm_text(rec.get("question")) or
                    _norm_candidates(base_rec.get("candidates")) != _norm_candidates(rec.get("candidates"))):
                validation["identity_mismatches"].append({
                    "video_id": key[0], "sample_idx": key[1], "reason": "question_or_candidates",
                })

    if baseline_records:
        full_hash = identity_sha256(baseline_records)
        result_hash = identity_sha256(data)
        validation["identity_hash_match"] = (
            len(data) == len(baseline_records) and result_hash == full_hash)
        if validation["identity_hash_match"] is False and len(data) < len(baseline_records):
            validation["warnings"].append(
                "result file is a subset; hash equality is not expected, per-key identity/group "
                "checks decide pairing")
        if meta_baseline.get("identity_sha256") and meta_baseline.get("identity_sha256") != full_hash:
            validation["warnings"].append("metadata baseline identity hash disagrees with --baseline")
    elif meta_baseline.get("identity_sha256"):
        validation["identity_hash_match"] = (
            identity_sha256(data) == meta_baseline.get("identity_sha256"))

    validation["comparable"] = bool(
        meta is not None
        and not validation["group_mismatches"]
        and not validation["identity_mismatches"]
        and not validation["duplicate_result_keys"]
        and not validation["duplicate_baseline_keys"]
        and not validation["unmatched_result_keys"]
        and validation["oracle_independent_path"] is not False
        and (validation["baseline_hash_match"] is not False if baseline_path else True)
    )

    # Fixed group sizes come from the baseline file when supplied; otherwise they
    # are read from the results' stored baseline groups (less independently checked).
    fixed_groups: dict[str, dict[str, Any]] = {}
    group_source = "baseline_file" if baseline_path else "results_internal"
    if baseline_records:
        for group in ("SUFFICIENT", "INSUFFICIENT"):
            group_rows = [r for r in baseline_records if final_group(r) == group]
            scorable = [r for r in group_rows if baseline_correct(r) is not None]
            fixed_groups[group] = {
                "baseline_n": len(group_rows),
                "baseline_scorable": len(scorable),
                "baseline_unscorable": len(group_rows) - len(scorable),
                "baseline_accuracy": _accuracy(
                    [{"ok": baseline_correct(r)} for r in scorable], "ok"),
            }
    else:
        for group in ("SUFFICIENT", "INSUFFICIENT"):
            group_rows = [r for r in data if (r.get("baseline") or {}).get("group") == group]
            total_n = sum(1 for r in group_rows)
            correct_values = [(r.get("baseline") or {}).get("correct") for r in group_rows]
            scorable = [v for v in correct_values if isinstance(v, bool)]
            fixed_groups[group] = {
                "baseline_n": total_n,
                "baseline_scorable": len(scorable),
                "baseline_unscorable": total_n - len(scorable),
                "baseline_accuracy": (sum(1 for v in scorable if v) / len(scorable)
                                      if scorable else None),
            }

    per_group: dict[str, dict[str, Any]] = {}
    all_pairs: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    arm_scorable: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rec in data:
        group = (rec.get("baseline") or {}).get("group")
        if group not in ("SUFFICIENT", "INSUFFICIENT"):
            continue
        base_ok = (rec.get("baseline") or {}).get("correct")
        key = _key(rec)
        verified = True
        if baseline_path:
            verified = bool(key is not None and key in baseline_index
                            and final_group(baseline_index[key]) == group
                            and _norm_text(baseline_index[key].get("question")) == _norm_text(rec.get("question"))
                            and _norm_candidates(baseline_index[key].get("candidates"))
                            == _norm_candidates(rec.get("candidates")))
        for arm in arms:
            arm_row = (rec.get("arms") or {}).get(arm) or {}
            if arm_row.get("status") != "ok" or not isinstance(arm_row.get("correct"), bool):
                continue
            arm_scorable[group][arm].append(arm_row)
            if isinstance(base_ok, bool) and verified:
                all_pairs[group][arm].append({
                    "baseline_correct": base_ok,
                    "oracle_correct": arm_row["correct"],
                })

    for group in ("SUFFICIENT", "INSUFFICIENT"):
        entry = dict(fixed_groups[group])
        sources = [r for r in data if (r.get("baseline") or {}).get("group") == group]
        entry["result_rows"] = len(sources)
        entry["baseline_scorable_in_results"] = sum(
            1 for r in sources if isinstance((r.get("baseline") or {}).get("correct"), bool))
        entry["arms"] = {}
        for arm in arms:
            pairs = all_pairs[group].get(arm, [])
            n = len(pairs)
            base_acc = (sum(1 for p in pairs if p["baseline_correct"]) / n) if n else None
            oracle_acc = (sum(1 for p in pairs if p["oracle_correct"]) / n) if n else None
            scorable_rows = arm_scorable[group].get(arm, [])
            entry["arms"][arm] = {
                "paired_n": n,
                "baseline_accuracy_paired": base_acc,
                "oracle_accuracy_paired": oracle_acc,
                "paired_delta": (oracle_acc - base_acc) if n else None,
                "paired_delta_points": (100.0 * (oracle_acc - base_acc)) if n else None,
                "oracle_accuracy_all_scorable": _accuracy(scorable_rows, "correct"),
                "paired_valid": bool(n and (validation["comparable"] if baseline_path else True)),
            }
        per_group[group] = entry

    missing: list[dict[str, Any]] = []
    warning_rows: list[dict[str, Any]] = []
    error_counts: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    for rec in data:
        status_counts[str(rec.get("status") or "missing")] += 1
        for err in rec.get("errors") or []:
            code = str(err.get("code") or "unknown")
            error_counts[code] += 1
            missing.append({
                "record_type": rec.get("record_type"),
                "video_id": rec.get("video_id"),
                "sample_idx": rec.get("sample_idx"),
                **err,
            })
        for warn in rec.get("warnings") or []:
            code = str(warn.get("code") or "unknown")
            warning_counts[code] += 1
            warning_rows.append({
                "record_type": rec.get("record_type"),
                "video_id": rec.get("video_id"),
                "sample_idx": rec.get("sample_idx"),
                **warn,
            })
    for rec in non_data:
        code = (rec.get("errors") or [{}])[0].get("code") or rec.get("record_type")
        error_counts[str(code)] += 1
        missing.append({
            "record_type": rec.get("record_type"),
            "video_id": rec.get("video_id"),
            "sample_idx": rec.get("sample_idx"),
            "scope": "record",
            "code": code,
        })
    for bad in results["malformed"]:
        error_counts["malformed_result_jsonl"] += 1
        missing.append({"scope": "results", "code": "malformed_result_jsonl", **bad})

    report = {
        "protocol_notice": PROTOCOL_NOTICE,
        "results_path": str(Path(results_path)),
        "baseline_path": str(Path(baseline_path)) if baseline_path else None,
        "meta": {
            "arms": arms,
            "answerer": (meta or {}).get("answerer"),
            "paper_reference": (meta or {}).get("paper_reference"),
            "baseline_path": meta_baseline.get("path"),
            "oracle_path": meta_oracle.get("path"),
        },
        "validation": validation,
        "group_source": group_source,
        "fixed_groups": per_group,
        "missing_or_failed": {
            "n_records": sum(error_counts.values()),
            "by_code": dict(sorted(error_counts.items())),
            "status_counts": dict(sorted(status_counts.items())),
            "records": missing,
        },
        "warnings_or_risks": {
            "n_records": sum(warning_counts.values()),
            "by_code": dict(sorted(warning_counts.items())),
            "records": warning_rows,
            "note": "Literal caption/gold equality is not treated as leakage; verify "
                    "independent authorized provenance and target-time alignment separately.",
        },
    }
    return report


def _fmt_acc(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.1f}%"


def print_summary(report: dict[str, Any]) -> None:
    v = report["validation"]
    print("Oracle calibration analysis (new protocol; not paper +1.4/+6.5)")
    print(f"  comparable: {v['comparable']}  baseline_hash_match: {v['baseline_hash_match']}  "
          f"identity_hash_match: {v['identity_hash_match']}")
    if (v["group_mismatches"] or v["identity_mismatches"] or v["unmatched_result_keys"]
            or v["duplicate_result_keys"] or v["duplicate_baseline_keys"]
            or v["input_independence_failures"]):
        print(f"  paired-delta checks: group_mismatches={len(v['group_mismatches'])} "
              f"identity_mismatches={len(v['identity_mismatches'])} "
              f"unmatched={len(v['unmatched_result_keys'])} "
              f"duplicate_results={len(v['duplicate_result_keys'])} "
              f"duplicate_baseline={len(v['duplicate_baseline_keys'])} "
              f"input_independence_failures={len(v['input_independence_failures'])}")
    for group, entry in report["fixed_groups"].items():
        print(f"  {group}: fixed baseline n={entry['baseline_n']} "
              f"(scorable={entry['baseline_scorable']}, unscorable={entry['baseline_unscorable']}), "
              f"result rows={entry['result_rows']}")
        print(f"    baseline accuracy (fixed group): {_fmt_acc(entry['baseline_accuracy'])}")
        for arm, stats in entry["arms"].items():
            delta = stats["paired_delta_points"]
            delta_s = "n/a" if delta is None else f"{delta:+.1f} pt"
            print(f"    {arm}: paired n={stats['paired_n']} "
                  f"baseline={_fmt_acc(stats['baseline_accuracy_paired'])} "
                  f"oracle={_fmt_acc(stats['oracle_accuracy_paired'])} delta={delta_s} "
                  f"(valid={stats['paired_valid']})")
    mf = report["missing_or_failed"]
    print(f"  missing/failed events: {mf['n_records']}  statuses: {mf['status_counts']}")
    if mf["by_code"]:
        print(f"  by code: {mf['by_code']}")
    risks = report["warnings_or_risks"]
    if risks["n_records"]:
        print(f"  warnings/risks: {risks['n_records']}  by code: {risks['by_code']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze experiments/oracle_calibration.py output with paired group metrics.")
    parser.add_argument("results", help="oracle calibration result JSONL")
    parser.add_argument("--baseline", help="original baseline result JSONL for independent checks")
    parser.add_argument("--json-out", help="write the full JSON report here")
    args = parser.parse_args(argv)
    report = analyze(args.results, args.baseline)
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_summary(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
