#!/usr/bin/env python3
"""Analyze evidence-volume study outputs without rerunning models.

Three operations:

``paired``
    Generic paired before/after analysis of existing mainline JSONL runs (e.g.
    REVEAL vs. an unverified/ablation arm). Both runs must contain exactly the
    same question IDs, matching question/options content, matching question
    types and, when both records carry gold answers, matching gold answers.
    Different question sets are rejected rather than pooled. Reports per-type
    and overall accuracy plus percentage-point deltas; no significance test is
    run or claimed. This does not require an ``evidence_volume`` protocol.

``compare``
    Compare several ``k<K>.jsonl`` runs from ``experiments/evidence_volume.py``.
    Every run must share the exact same question-ID set and question content,
    the same study protocol and strategy, and have unique sample identities.
    Different question sets, duplicate sample IDs, mixed protocols/strategies,
    or repeated ``k`` labels are rejected instead of being treated as
    comparable. The output is descriptive: per-run accuracy, same-question-set
    before/after deltas versus a baseline ``k``, and per-question-type deltas.
    No significance test is run or claimed.

``trace``
    Export the actual records of one study run in a readable JSONL form. Fields
    are copied from the input records; nothing is synthesized. Missing fields
    stay ``null``.

This tool does not reconstruct historical paper runs and makes no claim that a
new evidence-volume protocol matches a historical figure.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class StudyAnalysisError(ValueError):
    """Inputs are not valid comparable study data."""


def _load_analyze_results():
    path = ROOT / "tools" / "analyze_results.py"
    spec = importlib.util.spec_from_file_location("reveal_analyze_results", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_ANALYZE = _load_analyze_results()


def _parse_run_arg(value: str) -> tuple[str, str]:
    if "=" in value:
        label, path = value.split("=", 1)
        label, path = label.strip(), path.strip()
        if not label or not path:
            raise StudyAnalysisError("run must be LABEL=PATH")
        return label, path
    raise StudyAnalysisError("run must be LABEL=PATH (label is the k value, e.g. k8=path)")


def _load_run(path: str | Path) -> dict[str, Any]:
    loaded = _ANALYZE.read_jsonl(path)
    records, duplicate_info = _ANALYZE._deduplicate_records(loaded["records"], "error")
    if not records:
        raise StudyAnalysisError(f"{path}: no result records")
    return {
        "path": str(path),
        "headers": loaded["headers"],
        "records": records,
        "duplicate_info": duplicate_info,
        "malformed": loaded["malformed"],
    }


def _run_k(records: list[dict[str, Any]], label: str, path: str) -> int:
    values = {rec.get("k") for rec in records}
    if None in values or len(values) != 1:
        raise StudyAnalysisError(
            f"{path}: records do not carry one consistent 'k' field "
            f"(values={sorted(str(v) for v in values)}). Is this an "
            "experiments/evidence_volume.py run?"
        )
    k = int(next(iter(values)))
    try:
        label_k = int(str(label).lstrip("kK"))
    except ValueError:
        label_k = None
    if label_k is not None and label_k != k:
        raise StudyAnalysisError(
            f"{path}: label {label!r} implies k={label_k}, but records say k={k}"
        )
    return k


def _run_protocol(records: list[dict[str, Any]], path: str) -> tuple[str, str]:
    protocols = {str(rec.get("study_protocol") or "") for rec in records}
    strategies = {str(rec.get("strategy") or "") for rec in records}
    if len(protocols) != 1 or not next(iter(protocols)).startswith("evidence_volume"):
        raise StudyAnalysisError(
            f"{path}: records do not share one evidence_volume study_protocol "
            f"(got {sorted(protocols)})"
        )
    if len(strategies) != 1 or not next(iter(strategies)):
        raise StudyAnalysisError(
            f"{path}: records do not share one retrieval strategy (got {sorted(strategies)})"
        )
    return next(iter(protocols)), next(iter(strategies))


def _accuracy(records: Iterable[dict[str, Any]]) -> tuple[int, int, float | None]:
    n = 0
    correct = 0
    for rec in records:
        value = rec.get("correct")
        if not isinstance(value, bool):
            raise StudyAnalysisError(
                "record has no boolean 'correct' field; cannot compute accuracy "
                f"for sample_idx={rec.get('sample_idx')!r}"
            )
        n += 1
        correct += int(value)
    return n, correct, (correct / n if n else None)


def compare_runs(
    runs: list[tuple[str, str | Path]],
    *,
    baseline: str | None = None,
) -> dict[str, Any]:
    """Compare k runs that share one question set; reject incomparable inputs."""
    if len(runs) < 2:
        raise StudyAnalysisError("compare requires at least two k runs")
    labels = [label for label, _ in runs]
    if len(set(labels)) != len(labels):
        raise StudyAnalysisError("run labels must be unique")

    loaded = [_load_run(path) for _, path in runs]
    protocol = None
    strategy = None
    k_by_label: dict[str, int] = {}
    for (label, path), run in zip(runs, loaded):
        protocol, strategy = _run_protocol(run["records"], path)
        k_by_label[label] = _run_k(run["records"], label, path)

    if len(set(k_by_label.values())) != len(k_by_label):
        raise StudyAnalysisError(f"each run must use a distinct k; got {k_by_label}")
    protocols = {_run_protocol(run["records"], run["path"])[0] for run in loaded}
    strategies = {_run_protocol(run["records"], run["path"])[1] for run in loaded}
    if len(protocols) != 1 or len(strategies) != 1:
        raise StudyAnalysisError(
            f"mixed study protocols/strategies are not comparable: {protocols} / {strategies}"
        )

    # Same question IDs *and* content, with no missing identities.
    summaries = [
        _ANALYZE.summarize_records(label, path, duplicate_policy="error")
        for label, path in runs
    ]
    comparable, reason, warnings = _ANALYZE._question_set_comparability(summaries)
    if not comparable:
        raise StudyAnalysisError(
            f"runs are not comparable ({reason}): {' '.join(warnings)}"
        )
    for summary, (label, path) in zip(summaries, runs):
        ident = summary["question_identity"]
        if ident["content_available"] != summary["n_records"]:
            raise StudyAnalysisError(
                f"{path}: missing question/options content; cannot verify identity"
            )

    # identity -> (question_type, correct) using the shared analyzer identity.
    per_run: dict[str, dict[str, tuple[Any, bool]]] = {}
    types: set[str] = set()
    for (label, path), run in zip(runs, loaded):
        mapping: dict[str, tuple[Any, bool]] = {}
        for rec in run["records"]:
            identifier, _ = _ANALYZE._question_identity(rec)
            if identifier is None or identifier in mapping:
                raise StudyAnalysisError(
                    f"{path}: missing or duplicate question identity {identifier!r}"
                )
            value = rec.get("correct")
            if not isinstance(value, bool):
                raise StudyAnalysisError(
                    f"{path}: sample {rec.get('sample_idx')!r} lacks boolean 'correct'"
                )
            qtype = str(rec.get("question_type") or "(missing question_type)")
            types.add(qtype)
            mapping[identifier] = (qtype, value)
        per_run[label] = mapping

    identity_sets = {frozenset(mapping) for mapping in per_run.values()}
    if len(identity_sets) != 1:
        raise StudyAnalysisError(
            "runs contain different question identities; not comparable as a paired k study"
        )

    if baseline is None:
        baseline = min(k_by_label, key=lambda label: k_by_label[label])
    if baseline not in per_run:
        raise StudyAnalysisError(f"unknown baseline {baseline!r}; choose one of {labels}")

    def _type_scores(mapping: dict[str, tuple[Any, bool]]) -> dict[str, tuple[int, int]]:
        scores: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for qtype, correct in mapping.values():
            scores[qtype][0] += 1
            scores[qtype][1] += int(correct)
        return {qtype: (n, c) for qtype, (n, c) in scores.items()}

    baseline_scores = _type_scores(per_run[baseline])
    run_reports: list[dict[str, Any]] = []
    for label, path in runs:
        mapping = per_run[label]
        n, correct, acc = _accuracy(
            [{"correct": value} for _, value in mapping.values()]
        )
        type_scores = _type_scores(mapping)
        type_deltas: dict[str, dict[str, Any]] = {}
        for qtype in sorted(types):
            base_n, base_c = baseline_scores.get(qtype, (0, 0))
            run_n, run_c = type_scores.get(qtype, (0, 0))
            if base_n != run_n:
                raise StudyAnalysisError(
                    f"type {qtype!r} has different n in {baseline!r} and {label!r}; "
                    "runs are not paired"
                )
            base_acc = base_c / base_n if base_n else None
            run_acc = run_c / run_n if run_n else None
            type_deltas[qtype] = {
                "n": run_n,
                f"accuracy_all_{baseline}": base_acc,
                f"accuracy_all_{label}": run_acc,
                "delta_accuracy_all": (
                    None if base_acc is None or run_acc is None else run_acc - base_acc
                ),
            }
        base_n, base_c, base_acc = _accuracy(
            [{"correct": value} for _, value in per_run[baseline].values()]
        )
        run_reports.append({
            "label": label,
            "path": str(path),
            "k": k_by_label[label],
            "n": n,
            "correct": correct,
            "accuracy_all": acc,
            "delta_vs_baseline": None if acc is None or base_acc is None else acc - base_acc,
            "by_question_type": type_deltas,
        })

    malformed = sum(len(run["malformed"]) for run in loaded)
    return {
        "study_protocol": protocol,
        "strategy": strategy,
        "comparable": True,
        "comparability_reason": reason,
        "baseline": baseline,
        "question_ids": {
            "count": len(next(iter(identity_sets))),
            "ids_sha256": summaries[0]["question_identity"]["ids_sha256"],
            "content_sha256": summaries[0]["question_identity"]["content_sha256"],
            "identity_fields": ["uid", "question_id", "sample_idx"],
        },
        "runs": run_reports,
        "warnings": warnings + (
            [f"{malformed} malformed JSONL line(s) skipped"] if malformed else []
        ),
        "inference": (
            "Descriptive same-question-set deltas only; no significance test was "
            "performed or is claimed. Different question sets, duplicate IDs, or "
            "mixed protocols are rejected."
        ),
    }


def _paired_correct(record: dict[str, Any], path: str) -> bool:
    """Return correctness for accuracy over all paired questions.

    Prefers the harness's boolean ``correct``. Otherwise mirrors
    ``analyze_results``'s accuracy_all convention: explicit errors / missing
    predictions count as incorrect rather than being dropped.
    """
    value = record.get("correct")
    if isinstance(value, bool):
        return value
    scorable, correct = _ANALYZE._prediction_status(record)
    if correct is not None:
        return bool(correct)
    if not scorable:
        return False
    raise StudyAnalysisError(
        f"{path}: cannot determine correctness for question "
        f"{record.get('sample_idx', record.get('uid', record.get('question_id')))!r}"
    )


def _paired_identity(record: dict[str, Any], path: str) -> str:
    identifier, _ = _ANALYZE._question_identity(record)
    if identifier is None:
        raise StudyAnalysisError(
            f"{path}: record lacks uid/question_id/sample_idx question identity"
        )
    return identifier


def _paired_content(record: dict[str, Any], path: str) -> str:
    if record.get("question") is None or record.get("candidates") is None:
        raise StudyAnalysisError(
            f"{path}: question/candidates absent for identity "
            f"{record.get('sample_idx', record.get('uid', record.get('question_id')))!r}; "
            "cannot verify paired content"
        )
    _, content = _ANALYZE._question_identity(record)
    if content is None:
        raise StudyAnalysisError(
            f"{path}: could not build question/options content identity"
        )
    return content


def compare_paired(
    before_path: str | Path,
    after_path: str | Path,
) -> dict[str, Any]:
    """Paired before/after accuracy for existing mainline-style JSONL runs.

    Strictly requires the same question-ID set, matching question/options
    content, matching question types, and matching gold answers when both sides
    provide one. Different question sets are rejected, never aggregated. The
    output is descriptive only.
    """
    before = _load_run(before_path)
    after = _load_run(after_path)

    def _index(run: dict[str, Any]) -> dict[str, dict[str, Any]]:
        mapping: dict[str, dict[str, Any]] = {}
        for rec in run["records"]:
            identifier = _paired_identity(rec, run["path"])
            if identifier in mapping:
                raise StudyAnalysisError(
                    f"{run['path']}: duplicate question identity {identifier!r}"
                )
            # Validate content availability up front.
            _paired_content(rec, run["path"])
            mapping[identifier] = rec
        return mapping

    before_by_id = _index(before)
    after_by_id = _index(after)
    before_ids = set(before_by_id)
    after_ids = set(after_by_id)
    if before_ids != after_ids:
        only_before = sorted(before_ids - after_ids)
        only_after = sorted(after_ids - before_ids)
        raise StudyAnalysisError(
            "before/after runs have different question-ID sets; refusing to aggregate. "
            f"only_before={len(only_before)} only_after={len(only_after)} "
            f"examples_before={only_before[:3]} examples_after={only_after[:3]}"
        )
    if not before_ids:
        raise StudyAnalysisError("no paired questions found")

    warnings: list[str] = []
    missing_gold = 0
    rows: list[tuple[str, str, bool, bool]] = []  # (id, type, before_correct, after_correct)
    for identifier in sorted(before_ids):
        rec_b = before_by_id[identifier]
        rec_a = after_by_id[identifier]
        if _paired_content(rec_b, before["path"]) != _paired_content(rec_a, after["path"]):
            raise StudyAnalysisError(
                f"question/options content differs for identity {identifier!r}; "
                "not a paired question set"
            )

        type_b = str(rec_b.get("question_type") or "(missing question_type)")
        type_a = str(rec_a.get("question_type") or "(missing question_type)")
        if type_b != type_a:
            raise StudyAnalysisError(
                f"question_type differs for identity {identifier!r}: "
                f"before={type_b!r} after={type_a!r}"
            )

        gold_b = rec_b.get("gold_answer")
        if gold_b is None:
            gold_b = rec_b.get("gold")
        gold_a = rec_a.get("gold_answer")
        if gold_a is None:
            gold_a = rec_a.get("gold")
        if gold_b is not None and gold_a is not None:
            if str(gold_b) != str(gold_a):
                raise StudyAnalysisError(
                    f"gold answer differs for identity {identifier!r}: "
                    f"before={gold_b!r} after={gold_a!r}"
                )
        elif gold_b is None and gold_a is None:
            missing_gold += 1
        else:
            missing_gold += 1
            warnings.append(
                f"identity {identifier!r}: gold answer present on only one side; not compared"
            )

        rows.append((
            identifier,
            type_b,
            _paired_correct(rec_b, before["path"]),
            _paired_correct(rec_a, after["path"]),
        ))

    def _metrics(items: list[tuple[str, str, bool, bool]]) -> dict[str, Any]:
        n = len(items)
        before_correct = sum(1 for _, _, b, _ in items if b)
        after_correct = sum(1 for _, _, _, a in items if a)
        before_acc = before_correct / n if n else None
        after_acc = after_correct / n if n else None
        return {
            "n": n,
            "before_correct": before_correct,
            "after_correct": after_correct,
            "before_accuracy_all": before_acc,
            "after_accuracy_all": after_acc,
            "delta_accuracy_all": (
                None if before_acc is None or after_acc is None else after_acc - before_acc
            ),
            "delta_pp": (
                None if before_acc is None or after_acc is None
                else (after_acc - before_acc) * 100.0
            ),
        }

    by_type: dict[str, dict[str, Any]] = {}
    type_names = sorted({qtype for _, qtype, _, _ in rows})
    for qtype in type_names:
        by_type[qtype] = _metrics([row for row in rows if row[1] == qtype])

    report = {
        "kind": "paired_before_after_existing_runs",
        "before": {"path": str(before_path)},
        "after": {"path": str(after_path)},
        "n_questions": len(rows),
        "question_ids": {
            "count": len(rows),
            "identity_fields": ["uid", "question_id", "sample_idx"],
            "content_checked": "question and candidates",
            "gold_checked_when_present": True,
        },
        "overall": _metrics(rows),
        "by_question_type": by_type,
        "paired_question_types": type_names,
        "warnings": warnings,
        "inference": (
            "Descriptive paired before/after accuracy and percentage-point delta only; "
            "no significance test was performed or is claimed. Different question "
            "sets, mismatched content/types/gold, or duplicate IDs are rejected."
        ),
    }
    report["gold_comparison"] = {
        "both_present": len(rows) - missing_gold,
        "missing_or_one_sided": missing_gold,
    }
    return report


def export_trace(
    path: str | Path,
    out_path: str | Path,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    """Write a readable JSONL trace of the *actual* input records."""
    run = _load_run(path)
    records = run["records"]
    if limit is not None:
        records = records[: int(limit)]
    keys = (
        "video_id", "sample_idx", "uid", "question_id", "question_type",
        "question", "candidates", "gold_answer", "pred_letter", "pred_text",
        "correct", "k", "strategy", "actual_n_evidence", "n_evidence_to_answer",
        "evidence_chunk_ids", "queries", "volume_budget", "volume_trace",
        "trace_iters", "error", "elapsed",
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            row = {key: rec.get(key) for key in keys if key in rec}
            row["_source_path"] = str(path)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "path": str(out),
        "source": str(path),
        "n_records": len(records),
        "keys": [key for key in keys if any(key in rec for rec in records)],
        "note": "Fields are copied from the input run; missing fields are omitted, never invented.",
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "MISSING"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _print_compare(report: dict[str, Any]) -> None:
    print(f"== evidence-volume comparison ({report['study_protocol']}, "
          f"strategy={report['strategy']}) ==")
    print(f"baseline: {report['baseline']}  questions: {report['question_ids']['count']}  "
          f"comparable={report['comparable']}")
    print("k\tn\tscored\taccuracy_all\tdelta_vs_baseline")
    for run in report["runs"]:
        print(f"{run['k']}\t{run['n']}\t{run['correct']}\t"
              f"{_fmt(run['accuracy_all'])}\t{_fmt(run['delta_vs_baseline'])}")
    print("per-type (before -> after, delta):")
    base_label = report["baseline"]
    for run in report["runs"]:
        label = run["label"]
        print(f"  k={run['k']}:")
        for qtype, item in run["by_question_type"].items():
            before = item.get(f"accuracy_all_{base_label}")
            after = item.get(f"accuracy_all_{label}")
            print(f"    {qtype}: n={item['n']} {_fmt(before)} -> {_fmt(after)} "
                  f"delta={_fmt(item['delta_accuracy_all'])}")
    for warning in report["warnings"]:
        print(f"warning: {warning}")
    print(f"note: {report['inference']}\n")


def _print_paired(report: dict[str, Any]) -> None:
    print("== paired before/after (existing runs, same question set) ==")
    print(f"before: {report['before']['path']}")
    print(f"after:  {report['after']['path']}")
    print(f"paired questions: {report['n_questions']}")
    overall = report["overall"]

    def _pct(value: Any) -> str:
        return "MISSING" if value is None else f"{value * 100:.2f}%"

    def _pp(value: Any) -> str:
        return "MISSING" if value is None else f"{value:+.2f} pp"

    print("question_type\tn\tbefore\tafter\tdelta")
    for qtype, item in report["by_question_type"].items():
        print(f"{qtype}\t{item['n']}\t{_pct(item['before_accuracy_all'])}\t"
              f"{_pct(item['after_accuracy_all'])}\t{_pp(item['delta_pp'])}")
    print(f"overall\t{overall['n']}\t{_pct(overall['before_accuracy_all'])}\t"
          f"{_pct(overall['after_accuracy_all'])}\t{_pp(overall['delta_pp'])}")
    for warning in report["warnings"]:
        print(f"warning: {warning}")
    print(f"note: {report['inference']}\n")


def _print_trace(report: dict[str, Any]) -> None:
    print(f"trace: {report['source']} -> {report['path']} ({report['n_records']} records)")
    print(f"note: {report['note']}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    compare = sub.add_parser("compare", help="compare k runs on one question set")
    compare.add_argument("--run", dest="runs", action="append", required=True,
                         metavar="K=PATH",
                         help="k run, repeat for each volume (labels must be unique)")
    compare.add_argument("--baseline", default=None,
                         help="baseline label (default: smallest k)")
    compare.add_argument("--json-out", type=Path)

    paired = sub.add_parser(
        "paired", help="paired before/after accuracy on one existing question set")
    paired.add_argument("--before", required=True,
                        help="existing mainline-style JSONL for the before condition")
    paired.add_argument("--after", required=True,
                        help="existing mainline-style JSONL for the after condition")
    paired.add_argument("--json-out", type=Path)

    trace = sub.add_parser("trace", help="export real records of one k run")
    trace.add_argument("run", help="path to k<K>.jsonl")
    trace.add_argument("--out", required=True, help="output JSONL trace path")
    trace.add_argument("--limit", type=int, default=None,
                       help="optional first-N records")
    return parser


def _write_json(path: Path | None, payload: Any) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "compare":
            runs = [_parse_run_arg(value) for value in args.runs]
            report = compare_runs(runs, baseline=args.baseline)
            _print_compare(report)
            _write_json(args.json_out, report)
            return 0
        if args.command == "paired":
            report = compare_paired(args.before, args.after)
            _print_paired(report)
            _write_json(args.json_out, report)
            return 0
        if args.command == "trace":
            report = export_trace(args.run, args.out, limit=args.limit)
            _print_trace(report)
            return 0
    except (OSError, ValueError) as exc:
        print(f"analyze_studies.py: {exc}", file=sys.stderr)
        return 2
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
