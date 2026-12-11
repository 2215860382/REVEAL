"""Evidence-volume study: verifier-off, fixed whole-question evidence cap.

This is a **new, explicitly named protocol**, not a reproduction of a paper
figure. The historical figure's exact query set / ordering was not available in
this repository, so nothing here is claimed to match those historical numbers.
See ``PROTOCOL_NOTE``.

What the protocol does
----------------------
* No verifier and no rubric: retrieval runs once per question under a fixed
  final evidence cap ``k``; the answerer then sees at most ``k`` chunks.
* ``k`` is the **whole-question** cap, not a per-query budget. Retrieval is
  driven either by:
    - ``question``: a single query equal to the question text; or
    - ``decompose``: the existing mainline iter-0 planner decomposition, whose
      sub-queries share the same single ``k`` (round-robin quotas + fill passes).
  The chosen strategy is recorded in every result record.
* Retrieval reuses the mainline BGE / MemoryBank / ``_multi_pool_retrieve`` and
  the existing ``Answerer``. Chunk ids are excluded across queries and
  near-duplicates are filtered before admission.
* The merged-pool caps are derived from ``k`` (``l1_pool_cap >= k`` by default),
  so a volume above the mainline 14-candidate pool is never silently capped.
  Explicit caps that cannot reach ``k`` are rejected rather than truncated.
* No keyframes / visual route: the answerer receives text evidence only, so the
  measured evidence volume is the chunk count.

CLI contract
------------
``--help`` and plan mode are model-free. Plan mode is the default; actual model
and dataset execution requires an explicit ``--execute``. Each requested ``k``
gets its own ``k<K>.jsonl`` under ``--out-dir``; existing target files or a
mismatched study manifest abort before any model is loaded.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROTOCOL = "evidence_volume_v1"
PIPELINE_NAME = "evidence_volume"
PROTOCOL_NOTE = (
    "New executable protocol implemented from the current retrieval/answer code. "
    "The historical figure's exact query selection and retrieval ordering were not "
    "available here; exact historical consistency is unconfirmed. Do not report "
    "these runs as a reproduction of the paper's original numbers."
)
DEFAULT_KS = (4, 8, 12, 16, 20)
DEFAULT_DEDUP = 0.9


class EvidenceVolumeError(ValueError):
    """Invalid study configuration (bad budget, protocol collision, ...)."""


# ── Budget resolution ───────────────────────────────────────────────────────

def resolve_volume_budget(
    k: int,
    *,
    l1_pool_cap: int | None = None,
    l2_cap: int | None = None,
    l3_cap: int | None = None,
    coarse_top_k: int | None = None,
) -> dict[str, int]:
    """Resolve per-question caps for a final evidence cap ``k``.

    Defaults deliberately scale with ``k`` so the merged pool can supply ``k``
    candidates (the mainline 8/4/2 pool caps at 14). An explicitly supplied
    ``l1_pool_cap``/``coarse_top_k`` smaller than ``k`` is rejected: multi-pass
    retrieval could still fill up to the pool total, but a single query could not,
    which would make the nominal ``k`` misleading.
    """
    try:
        k = int(k)
    except (TypeError, ValueError) as exc:
        raise EvidenceVolumeError(f"k must be a positive integer, got {k!r}") from exc
    if k < 1:
        raise EvidenceVolumeError(f"k must be a positive integer, got {k!r}")

    def _int(name: str, value: Any, default: int) -> int:
        if value is None:
            return int(default)
        try:
            out = int(value)
        except (TypeError, ValueError) as exc:
            raise EvidenceVolumeError(f"{name} must be a positive integer, got {value!r}") from exc
        if out < 1:
            raise EvidenceVolumeError(f"{name} must be a positive integer, got {value!r}")
        return out

    l1 = _int("l1_pool_cap", l1_pool_cap, max(8, k))
    l2 = _int("l2_cap", l2_cap, 4)
    l3 = _int("l3_cap", l3_cap, 2)
    coarse = _int("coarse_top_k", coarse_top_k, max(8, k))

    if l1_pool_cap is not None and l1 < k:
        raise EvidenceVolumeError(
            f"l1_pool_cap={l1} is smaller than k={k}; the L1 pool could not supply "
            f"k evidence. Raise it to at least {k} or leave it unset."
        )
    if l1 + l2 + l3 < k:
        raise EvidenceVolumeError(
            f"merged pool caps l1+l2+l3 = {l1 + l2 + l3} < k={k}; the pool would "
            "silently cap the requested evidence volume. Raise the caps."
        )
    if coarse_top_k is not None and coarse < k:
        raise EvidenceVolumeError(
            f"coarse_top_k={coarse} is smaller than k={k}; a single pool query "
            f"could not return k evidence. Raise it to at least {k} or leave it unset."
        )
    return {
        "k": k,
        "l1_pool_cap": l1,
        "l2_cap": l2,
        "l3_cap": l3,
        "coarse_top_k": coarse,
    }


def parse_k_values(text: str | Iterable[int]) -> list[int]:
    """Parse ``"4,8,12"`` / ``[4, 8]`` into a sorted unique positive list."""
    if isinstance(text, str):
        raw: list[Any] = [part.strip() for part in text.split(",") if part.strip()]
    else:
        raw = list(text)
    values: list[int] = []
    seen: set[int] = set()
    for item in raw:
        try:
            value = int(item)
        except (TypeError, ValueError) as exc:
            raise EvidenceVolumeError(f"invalid k value: {item!r}") from exc
        if value < 1:
            raise EvidenceVolumeError(f"k values must be positive, got {value}")
        if value in seen:
            raise EvidenceVolumeError(f"duplicate k value: {value}")
        seen.add(value)
        values.append(value)
    if not values:
        raise EvidenceVolumeError("at least one k value is required")
    return sorted(values)


# ── Query strategies ────────────────────────────────────────────────────────

def _normalize_queries(queries: Iterable[str], *, max_subqueries: int | None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for query in queries:
        text = str(query or "").strip()
        if not text:
            continue
        key = " ".join(text.lower().split())
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    if max_subqueries is not None:
        out = out[: int(max_subqueries)]
    return out


def build_queries(
    strategy: str,
    question: str,
    candidates: Sequence[str],
    *,
    llm=None,
    planner_factory: Callable[[Any], Any] | None = None,
    max_subqueries: int | None = None,
) -> list[str]:
    """Return the queries whose retrieval shares one whole-question ``k``."""
    if strategy == "question":
        return [question]
    if strategy != "decompose":
        raise EvidenceVolumeError(f"unknown strategy: {strategy!r}")

    if planner_factory is None:
        from src.agents.planner import Planner as planner_factory  # type: ignore[assignment]
    if planner_factory is None:
        raise EvidenceVolumeError("decompose strategy requires a planner")
    planner = planner_factory(llm)
    plan = planner.decompose_iter0(question, list(candidates)) or {}
    queries = _normalize_queries(plan.get("queries") or [], max_subqueries=max_subqueries)
    if not queries:
        # Never silently run an empty retrieval: fall back to the question itself
        # and let the recorded query list make that visible.
        queries = [question]
    return queries


# ── Retrieval / answer loop ─────────────────────────────────────────────────

def _batch_admit(
    texts: Sequence[str],
    ids: Sequence[int],
    vecs: Sequence[Sequence[float]],
    *,
    seen_ids: set[int],
    kept_vecs: list[Sequence[float]],
    slot: int,
    dedup_threshold: float | None,
) -> tuple[list[str], list[int], list[list[float]]]:
    """Id-level exclusion plus optional cosine near-duplicate filtering."""
    b_t: list[str] = []
    b_i: list[int] = []
    b_v: list[list[float]] = []
    batch_ids: set[int] = set()
    for text, cid, vec in zip(texts, ids, vecs):
        cid = int(cid)
        if cid in seen_ids or cid in batch_ids:
            continue
        batch_ids.add(cid)
        b_t.append(text)
        b_i.append(cid)
        b_v.append(list(vec) if vec is not None else [])

    if dedup_threshold is not None and float(dedup_threshold) > 0 and b_v:
        from experiments.core.reveal import _dedup_by_similarity
        b_t, b_i, b_v = _dedup_by_similarity(
            b_t, b_i, b_v, list(kept_vecs), float(dedup_threshold)
        )
    return b_t[:slot], b_i[:slot], b_v[:slot]


def run_evidence_volume(
    question: str,
    candidates: Sequence[str],
    bank,
    embedder,
    answerer,
    llm=None,
    *,
    k: int,
    strategy: str = "question",
    task_type: str | None = None,
    evidence_dedup_threshold: float | None = DEFAULT_DEDUP,
    max_subqueries: int | None = None,
    max_time: float | None = None,
    l1_pool_cap: int | None = None,
    l2_cap: int | None = None,
    l3_cap: int | None = None,
    coarse_top_k: int | None = None,
    retrieve_fn: Callable[..., tuple[list, list, list]] | None = None,
    planner_factory: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Retrieve at most ``k`` chunks for one question, then answer (no verifier).

    ``retrieve_fn``/``planner_factory`` are injectable for model-free tests; the
    defaults are the mainline ``_multi_pool_retrieve`` and ``Planner``.
    """
    budget = resolve_volume_budget(
        k,
        l1_pool_cap=l1_pool_cap,
        l2_cap=l2_cap,
        l3_cap=l3_cap,
        coarse_top_k=coarse_top_k,
    )
    if retrieve_fn is None:
        from experiments.core.reveal import _multi_pool_retrieve as retrieve_fn  # type: ignore[assignment]

    candidates = list(candidates)
    queries = build_queries(
        strategy, question, candidates, llm=llm,
        planner_factory=planner_factory, max_subqueries=max_subqueries,
    )
    n_queries = len(queries)
    base_quota = max(1, math.ceil(budget["k"] / n_queries))

    kept_texts: list[str] = []
    kept_ids: list[int] = []
    kept_vecs: list[list[float]] = []
    seen_ids: set[int] = set()
    exhausted = [False] * n_queries
    trace: list[dict[str, Any]] = []

    passes = 0
    max_passes = 2 * n_queries + 2
    while len(kept_ids) < budget["k"] and passes < max_passes:
        active = [i for i in range(n_queries) if not exhausted[i]]
        if not active:
            break
        remaining = budget["k"] - len(kept_ids)
        if passes == 0:
            quota = min(base_quota, remaining)
        else:
            quota = max(1, math.ceil(remaining / len(active)))
        progressed = False

        for qi in active:
            if len(kept_ids) >= budget["k"]:
                break
            remaining = budget["k"] - len(kept_ids)
            slot = min(quota, remaining)
            if slot <= 0:
                break
            raw = retrieve_fn(
                queries[qi], bank, embedder,
                budget["coarse_top_k"], slot, set(seen_ids),
                max_time=max_time,
                l1_pool_cap=budget["l1_pool_cap"],
                l2_cap=budget["l2_cap"],
                l3_cap=budget["l3_cap"],
            )
            texts, ids, vecs = raw
            n_retrieved = len(ids)
            admit_t, admit_i, admit_v = _batch_admit(
                texts, ids, vecs,
                seen_ids=seen_ids,
                kept_vecs=kept_vecs,
                slot=slot,
                dedup_threshold=evidence_dedup_threshold,
            )
            n_admitted = len(admit_i)
            admitted_set = set(admit_i)
            if n_admitted:
                progressed = True
                kept_texts.extend(admit_t)
                kept_ids.extend(admit_i)
                kept_vecs.extend(admit_v)
            # Exclude both admitted and rejected-retrieved ids from later queries so a
            # repeated near-duplicate cannot be fetched forever; retrieval advances.
            seen_ids.update(int(cid) for cid in ids)
            if n_admitted == 0 and n_retrieved == 0:
                # This direction is genuinely exhausted while budget remained.
                exhausted[qi] = True
            trace.append({
                "pass": passes,
                "query_index": qi,
                "query": queries[qi],
                "slot": slot,
                "n_retrieved": n_retrieved,
                "n_admitted": n_admitted,
                "n_evidence_after": len(kept_ids),
            })

        passes += 1
        if not progressed:
            break

    # Defensive final cap: k is the whole-question ceiling.
    kept_texts = kept_texts[: budget["k"]]
    kept_ids = kept_ids[: budget["k"]]
    kept_vecs = kept_vecs[: budget["k"]]

    answer_result = answerer.answer(
        question,
        candidates,
        kept_texts,
        keyframe_images=(),
        evidence_chunk_ids=kept_ids,
        question_first=True,
    )
    result = dict(answer_result)
    result.update({
        "n_keyframes_to_answer": 0,
        "n_evidence_to_answer": len(kept_texts),
        "actual_n_evidence": len(kept_texts),
        "requested_k": budget["k"],
        "k": budget["k"],
        "strategy": strategy,
        "queries": list(queries),
        "evidence_chunk_ids": list(kept_ids),
        "evidence_texts": list(kept_texts),
        "volume_budget": dict(budget),
        "volume_trace": trace,
    })
    return result


# ── Result records / identity ───────────────────────────────────────────────

def build_result_record(
    sample,
    result: dict[str, Any] | None,
    *,
    k: int,
    strategy: str,
    budget: dict[str, int],
    elapsed: float | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Build one result row preserving the original sample identity.

    Prediction parsing mirrors ``experiments/reveal_27b.py`` so accuracy uses
    the same gold-option-text comparison. Missing predictions count as wrong.
    """
    candidates = list(getattr(sample, "candidates", []) or [])
    gold = getattr(sample, "answer", None)
    raw_ans = str((result or {}).get("answer", "") or "")
    pred_letter = raw_ans[:1].upper() if raw_ans else ""
    if not pred_letter:
        try:
            from src.eval.parse_answer import parse_letter
            pred_letter = parse_letter(str((result or {}).get("raw", "") or ""), len(candidates)) or ""
        except Exception:
            pred_letter = ""
    idx = ord(pred_letter) - ord("A") if pred_letter else -1
    pred_text = candidates[idx] if 0 <= idx < len(candidates) else ""
    correct = bool(pred_text) and pred_text == gold

    record: dict[str, Any] = {
        "study_protocol": PROTOCOL,
        "pipeline": PIPELINE_NAME,
        "video_id": getattr(sample, "video_id", None),
        "sample_idx": getattr(sample, "sample_idx", None),
        "uid": getattr(sample, "uid", None),
        "question_id": getattr(sample, "question_id", None),
        "question_type": getattr(sample, "question_type", None),
        "question": getattr(sample, "question", None),
        "candidates": candidates,
        "gold_answer": gold,
        "pred_letter": pred_letter,
        "pred_text": pred_text,
        "correct": correct,
        "k": int(k),
        "requested_k": int(k),
        "strategy": strategy,
        "actual_n_evidence": (result or {}).get("actual_n_evidence", 0),
        "n_evidence_to_answer": (result or {}).get("n_evidence_to_answer", 0),
        "n_keyframes_to_answer": (result or {}).get("n_keyframes_to_answer", 0),
        "evidence_chunk_ids": (result or {}).get("evidence_chunk_ids", []),
        "queries": (result or {}).get("queries"),
        "volume_budget": budget,
        "volume_trace": (result or {}).get("volume_trace"),
        "verifier_used": False,
        "rubric_used": False,
        "visual_route_frames": 0,
        "protocol_note": PROTOCOL_NOTE,
        "elapsed": round(float(elapsed), 2) if elapsed is not None else None,
        "error": error,
    }
    return record


# ── CLI plan / execute ──────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Verifier-off fixed evidence-volume study (new protocol). "
                    "Plan mode is model-free; --execute is required for model/data runs.",
    )
    ap.add_argument("--config", default=None,
                    help="Dataset config (only read in plan metadata / required by --execute)")
    ap.add_argument("--memory-dir", default=None,
                    help="Prebuilt MemoryBank directory (required by --execute)")
    ap.add_argument("--out-dir", default=None,
                    help="Study output directory; each k gets k<K>.jsonl (required by --execute)")
    ap.add_argument("--k", default=None,
                    help="Comma-separated whole-question evidence caps "
                         "(default: config studies.evidence_volume.k_values, else 4,8,12,16,20)")
    ap.add_argument("--strategy", choices=("question", "decompose"), default=None,
                    help="question = one question query; decompose = mainline iter-0 sub-queries "
                         "sharing the same k (default: config value, else question)")
    ap.add_argument("--l1-pool-cap", type=int, default=None,
                    help="L1 merged-pool cap (default: max(8, k)); must be >= k if set")
    ap.add_argument("--l2-cap", type=int, default=None,
                    help="L2 merged-pool cap (default: 4)")
    ap.add_argument("--l3-cap", type=int, default=None,
                    help="L3 merged-pool cap (default: 2)")
    ap.add_argument("--coarse-top-k", type=int, default=None,
                    help="Single-pool coarse candidates (default: max(8, k)); must be >= k if set")
    ap.add_argument("--evidence-dedup-threshold", type=float, default=None,
                    help="Cosine near-duplicate threshold for evidence admission "
                         "(default: config value, else 0.9; 0/negative disables)")
    ap.add_argument("--max-subqueries", type=int, default=None,
                    help="Optional cap on decompose sub-queries")
    ap.add_argument("--max-samples", type=int, default=None,
                    help="Optional first-N samples (smoke limit)")
    ap.add_argument("--plan", action="store_true",
                    help="Print the derived k/budget plan without loading models or data (default)")
    ap.add_argument("--execute", action="store_true",
                    help="Actually load data/models and run; without this only the plan is printed")
    ap.add_argument("--vlm-api-url", default=None)
    ap.add_argument("--vlm-api-model", default=None)
    ap.add_argument("--vlm-model", default=None)
    ap.add_argument("--vlm-gpu", default="cuda:0")
    ap.add_argument("--llm-api-url", default=None)
    ap.add_argument("--llm-api-model", default=None)
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--llm-gpu", default="cuda:1")
    ap.add_argument("--use-vllm", action="store_true")
    ap.add_argument("--embed-api-url", default=None)
    ap.add_argument("--bge-gpu", default="cuda:3")
    ap.add_argument("--no-keyframes", action="store_true",
                    help="Accepted for interface parity; this study never routes frames.")
    ap.add_argument("--sample-start", type=int, default=None)
    ap.add_argument("--sample-end", type=int, default=None)
    return ap


def _apply_config_defaults(args) -> None:
    """Fill unset study knobs from ``studies.evidence_volume`` in ``--config``."""
    study_cfg: dict[str, Any] = {}
    if args.config:
        try:
            import yaml
            raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        except OSError as exc:
            raise EvidenceVolumeError(f"cannot read config {args.config}: {exc}") from exc
        except Exception as exc:  # invalid YAML
            raise EvidenceVolumeError(f"cannot parse config {args.config}: {exc}") from exc
        study_cfg = ((raw.get("studies") or {}).get("evidence_volume") or {}) if isinstance(raw, dict) else {}

    if args.k is None:
        args.k = study_cfg.get("k_values", list(DEFAULT_KS))
    if args.strategy is None:
        args.strategy = study_cfg.get("strategy", "question")
    if args.strategy not in ("question", "decompose"):
        raise EvidenceVolumeError(f"unknown strategy in config: {args.strategy!r}")
    if args.evidence_dedup_threshold is None:
        args.evidence_dedup_threshold = float(
            study_cfg.get("evidence_dedup_threshold", DEFAULT_DEDUP))
    if args.max_subqueries is None and study_cfg.get("max_subqueries") is not None:
        args.max_subqueries = int(study_cfg["max_subqueries"])
    for attr in ("l1_pool_cap", "l2_cap", "l3_cap", "coarse_top_k"):
        if getattr(args, attr) is None and study_cfg.get(attr) is not None:
            setattr(args, attr, int(study_cfg[attr]))


def _plan_payload(args) -> dict[str, Any]:
    ks = parse_k_values(args.k)
    budgets = {
        k: resolve_volume_budget(
            k,
            l1_pool_cap=args.l1_pool_cap,
            l2_cap=args.l2_cap,
            l3_cap=args.l3_cap,
            coarse_top_k=args.coarse_top_k,
        )
        for k in ks
    }
    return {
        "study_protocol": PROTOCOL,
        "protocol_note": PROTOCOL_NOTE,
        "strategy": args.strategy,
        "verifier": "disabled",
        "rubric": "not_loaded",
        "visual_route": "disabled",
        "config": args.config,
        "memory_dir": args.memory_dir,
        "out_dir": args.out_dir,
        "k_values": ks,
        "budgets": budgets,
        "dedup_threshold": args.evidence_dedup_threshold,
        "max_subqueries": args.max_subqueries,
    }


def _print_plan(payload: dict[str, Any]) -> None:
    print("== evidence_volume plan (no models or datasets loaded) ==")
    print(f"protocol: {payload['study_protocol']}")
    print(f"strategy: {payload['strategy']}   verifier: {payload['verifier']}   "
          f"rubric: {payload['rubric']}   visual_route: {payload['visual_route']}")
    print(f"config: {payload['config']}   memory_dir: {payload['memory_dir']}")
    print(f"out_dir: {payload['out_dir']}")
    print("k\tl1_pool_cap\tl2_cap\tl3_cap\tcoarse_top_k")
    for k in payload["k_values"]:
        b = payload["budgets"][k]
        print(f"{k}\t{b['l1_pool_cap']}\t\t{b['l2_cap']}\t{b['l3_cap']}\t{b['coarse_top_k']}")
    print(f"dedup_threshold: {payload['dedup_threshold']}  "
          f"max_subqueries: {payload['max_subqueries']}")
    print("note: pass --execute to load data/models; plan and --help are model-free.")
    print(f"note: {PROTOCOL_NOTE}")


def _load_models(args, cfg: dict):
    """Load the reused mainline clients; only ever called from --execute."""
    from src.agents.answerer import Answerer
    from src.clients.vlm_client import VLMClient
    from src.clients.embedder import BGEM3Embedder
    from src.clients.llm_client import LLMClient

    vlm_model = args.vlm_model or cfg["models"]["vlm"]["model_path"]
    if args.vlm_api_url:
        vlm = VLMClient(model_path=vlm_model, api_url=args.vlm_api_url,
                        api_model=args.vlm_api_model)
    else:
        vlm = VLMClient(model_path=vlm_model, device=args.vlm_gpu)
    answerer = Answerer(vlm)

    if args.embed_api_url:
        embedder = BGEM3Embedder(api_url=args.embed_api_url)
    else:
        embedder = BGEM3Embedder(
            model_path=cfg["models"]["embedder"]["model_path"],
            use_fp16=cfg["models"]["embedder"].get("use_fp16", True),
            device=args.bge_gpu,
        )

    llm = None
    if args.strategy == "decompose":
        if args.llm_api_url:
            api_model = args.llm_api_model or "Qwen3.5-27B"
            llm = LLMClient(model_path=api_model, api_url=args.llm_api_url,
                            api_model=api_model)
        else:
            llm_model = args.llm_model or cfg["models"]["llm"]["model_path"]
            llm = LLMClient(
                model_path=llm_model,
                device=args.llm_gpu,
                dtype=cfg["models"]["llm"].get("dtype", "bfloat16"),
                attn_impl=cfg["models"]["llm"].get("attn_impl", "sdpa"),
                use_vllm=args.use_vllm,
            )
    return {"answerer": answerer, "embedder": embedder, "llm": llm}


def _study_manifest(payload: dict[str, Any], args, cfg: dict) -> dict[str, Any]:
    return {
        "study_protocol": PROTOCOL,
        "strategy": args.strategy,
        "verifier": "disabled",
        "rubric_used": False,
        "visual_route": "disabled",
        "benchmark": cfg.get("benchmark", {}).get("name"),
        "config": str(Path(args.config).resolve()) if args.config else None,
        "memory_dir": str(Path(args.memory_dir).resolve()) if args.memory_dir else None,
        "k_values": payload["k_values"],
        "budgets": payload["budgets"],
        "evidence_dedup_threshold": args.evidence_dedup_threshold,
        "max_subqueries": args.max_subqueries,
        "protocol_note": PROTOCOL_NOTE,
    }


def _check_out_dir(out_dir: Path, manifest: dict[str, Any], ks: Sequence[int]) -> None:
    if out_dir.exists():
        manifest_path = out_dir / "study_manifest.json"
        if manifest_path.exists():
            try:
                old = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise EvidenceVolumeError(
                    f"cannot read existing manifest {manifest_path}: {exc}"
                ) from exc
            for key in ("study_protocol", "strategy", "benchmark", "memory_dir"):
                if old.get(key) != manifest.get(key):
                    raise EvidenceVolumeError(
                        f"out-dir {out_dir} already contains a different protocol "
                        f"({key}: {old.get(key)!r} != {manifest.get(key)!r}); "
                        "choose a new --out-dir instead of mixing protocols."
                    )
        elif any(out_dir.glob("*.jsonl")):
            raise EvidenceVolumeError(
                f"out-dir {out_dir} already contains result JSONL but no study_manifest.json; "
                "refusing to mix protocols. Choose a new --out-dir."
            )
    for k in ks:
        target = out_dir / f"k{int(k)}.jsonl"
        if target.exists():
            raise EvidenceVolumeError(
                f"refusing to overwrite existing run: {target}. Choose a new --out-dir."
            )


def execute(args) -> int:
    if not args.config or not args.memory_dir or not args.out_dir:
        raise EvidenceVolumeError("--execute requires --config, --memory-dir and --out-dir")
    if args.strategy == "decompose" and not (args.llm_api_url or args.llm_model or args.config):
        raise EvidenceVolumeError("decompose strategy requires an LLM (api or local)")

    from src.config import load_config
    from experiments.reveal_27b import load_samples

    cfg = load_config(args.config)
    plan = _plan_payload(args)
    ks = plan["k_values"]
    out_dir = Path(args.out_dir)
    manifest = _study_manifest(plan, args, cfg)
    # Refuse before loading models/data.
    _check_out_dir(out_dir, manifest, ks)

    samples = load_samples(cfg)
    if args.sample_start is not None:
        samples = [s for s in samples if int(s.sample_idx) >= args.sample_start]
    if args.sample_end is not None:
        samples = [s for s in samples if int(s.sample_idx) < args.sample_end]
    if args.max_samples is not None:
        samples = samples[: int(args.max_samples)]
    if not samples:
        raise EvidenceVolumeError("no samples loaded")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "study_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    runtime = _load_models(args, cfg)

    memory_dir = Path(args.memory_dir)
    bank_cache: dict[str, Any] = {}

    def get_bank(video_id: str):
        if video_id in bank_cache:
            return bank_cache[video_id]
        vd = memory_dir / video_id
        if not (vd / "narrative.json").exists() and not (vd / "L1.jsonl").exists():
            return None
        from src.build_memory.core.bank_loader import load_bank
        bank = load_bank(vd)
        bank_cache[video_id] = bank
        return bank

    benchmark = cfg.get("benchmark", {}).get("name")
    summary: dict[str, Any] = {}
    for k in ks:
        budget = plan["budgets"][k]
        path = out_dir / f"k{int(k)}.jsonl"
        # Exclusive creation: never append to / overwrite a previous run.
        with path.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "record_type": "header",
                "study_protocol": PROTOCOL,
                "pipeline": PIPELINE_NAME,
                "benchmark": benchmark,
                "strategy": args.strategy,
                "k": int(k),
                "budget": budget,
                "verifier_used": False,
                "rubric_used": False,
                "visual_route": "disabled",
                "protocol_note": PROTOCOL_NOTE,
                "command": [sys.executable, *sys.argv],
            }, ensure_ascii=False) + "\n")
            n_correct = 0
            n_done = 0
            for sample in samples:
                t0 = time.time()
                result, err = None, None
                bank = get_bank(str(sample.video_id))
                if bank is None:
                    err = "bank_missing"
                else:
                    try:
                        result = run_evidence_volume(
                            sample.question,
                            sample.candidates,
                            bank,
                            runtime["embedder"],
                            runtime["answerer"],
                            runtime["llm"],
                            k=int(k),
                            strategy=args.strategy,
                            task_type=getattr(sample, "question_type", None),
                            evidence_dedup_threshold=args.evidence_dedup_threshold,
                            max_subqueries=args.max_subqueries,
                            l1_pool_cap=budget["l1_pool_cap"],
                            l2_cap=budget["l2_cap"],
                            l3_cap=budget["l3_cap"],
                            coarse_top_k=budget["coarse_top_k"],
                        )
                    except Exception as exc:  # keep one bad question from killing the sweep
                        err = str(exc)
                rec = build_result_record(
                    sample, result, k=int(k), strategy=args.strategy,
                    budget=budget, elapsed=time.time() - t0, error=err,
                )
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                n_done += 1
                n_correct += int(rec["correct"])
        acc = n_correct / n_done if n_done else float("nan")
        summary[str(k)] = {"n": n_done, "correct": n_correct, "accuracy_all": acc, "path": str(path)}
        print(f"k={k}: n={n_done} accuracy_all={acc:.4f} -> {path}")

    print("\n=== evidence_volume summary (accuracy over all records; errors as incorrect) ===")
    for k in ks:
        item = summary[str(k)]
        print(f"  k={k:<4} n={item['n']:<5} acc={item['accuracy_all']:.4f}")
    print(f"note: {PROTOCOL_NOTE}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        _apply_config_defaults(args)
        plan = _plan_payload(args)
        if not args.execute:
            _print_plan(plan)
            return 0
        return execute(args)
    except EvidenceVolumeError as exc:
        print(f"evidence_volume.py: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
