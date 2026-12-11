"""Standalone historical verifier-source arms extracted for auditability.

This module does not change the paper mainline and is not imported by
``experiments/core/reveal.py``. It preserves the direct/no-rubric sufficiency
prompt found in the historical source tree and exposes it as an independent,
injectable verifier for future controlled comparisons.

Provenance
----------
The prompt and return contract below are copied from the historical
``REVEAL_RUBRIC_OFF`` branch of ``src/agents/verifier.py`` at git commit
``a78a0d5`` (symbolic path: that file's ``_IMPLICIT_SUFF_SYS`` and
``_verify_implicit``). The driver scripts
``Overleaf/rebuttal_support/scripts/norubric_true_*.sh`` and
``norubric_true_rerun_*.sh`` invoked this path. The current mainline verifier no
longer exposes ``REVEAL_RUBRIC_OFF``.

No endpoints, credentials, absolute user paths, historical outputs, run counts,
or seeds are included here. This is an implementation extraction, not a
reproduction claim.

Missing generic/principle source
--------------------------------
The rebuttal scripts reference ``outputs/rubric/rubric_generic_weak.yaml`` and
``rubric_generic_single.yaml``, but those YAML files and their full score
boundaries are not present in the current tree or history. A handover document
records only the English description of the single generic criterion. That
description is preserved below as documentation, not as an executable rubric;
do not invent the missing weights, score boundaries, selection prompt, or
threshold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from src.agents.verifier import _inject_images
from src.utils.extract_json import extract_json


DIRECT_SUFFICIENCY_PROMPT = (
    "You are the sufficiency gate for a multiple-choice question about a long video. Judge "
    "HOLISTICALLY — there is no scoring rubric. Read the question, all options, and the EVIDENCE "
    "retrieved so far, then decide: is that evidence enough to confidently pick the correct "
    "option and rule the others out?\n"
    "  - sufficient=true  → answer now from the evidence already retrieved.\n"
    "  - sufficient=false → keep retrieving; in \"missing_evidence_analysis\" name ONLY the "
    "specific fact, event, or moment still MISSING that must be retrieved next, phrased as the "
    "thing to search for — do NOT restate evidence already found. If sufficient, use \"\".\n"
    'Output ONLY this JSON, no prose: {"sufficient": true|false, "missing_evidence_analysis": "..."}'
)

HISTORICAL_GENERIC_SINGLE_CRITERION_DESCRIPTION = (
    "Evidence must directly address the question and uniquely support one option"
)
HISTORICAL_GENERIC_CRITERION_STATUS = (
    "description_only_full_yaml_missing: the referenced rubric_generic_weak.yaml / "
    "rubric_generic_single.yaml was not found; score boundaries, weight and threshold are unknown"
)


def format_evidence(evidence_texts: Sequence[str]) -> str:
    if not evidence_texts:
        return "(no evidence retrieved yet)"
    return "\n".join(f"[E{i + 1}] {text}" for i, text in enumerate(evidence_texts))


@dataclass(frozen=True)
class DirectSufficiencyResult:
    label: str
    rubric_criteria_scores: dict
    rubric_score: float
    missing_evidence_analysis: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "rubric_criteria_scores": dict(self.rubric_criteria_scores),
            "rubric_score": self.rubric_score,
            "missing_evidence_analysis": self.missing_evidence_analysis,
        }


class DirectSufficiencyVerifier:
    """Independent direct binary continue-or-answer gate (no rubric).

    The class matches the historical verifier return keys so it can be injected
    into a controlled experiment, while remaining disconnected from the
    paper-mainline implementation.
    """

    source = "historical_direct_binary_no_rubric"
    prompt_provenance = "src/agents/verifier.py@a78a0d5:_IMPLICIT_SUFF_SYS"

    def __init__(self, llm):
        self.llm = llm

    def verify(
        self,
        question: str,
        candidates: Sequence[str],
        evidence_texts: Sequence[str],
        keyframe_images=(),
    ) -> dict[str, Any]:
        options = "\n".join(
            f"  ({chr(ord('A') + i)}) {candidate}" for i, candidate in enumerate(candidates)
        )
        user = "\n\n".join([
            f"Question: {question}",
            f"Options:\n{options}",
            f"Evidence Chain:\n{format_evidence(evidence_texts)}",
            "Return the JSON now.",
        ])
        messages = [
            {"role": "system", "content": DIRECT_SUFFICIENCY_PROMPT},
            {"role": "user", "content": user},
        ]
        if keyframe_images and getattr(self.llm, "_api_endpoints", None):
            messages[-1] = _inject_images(messages[-1], keyframe_images)
        raw = self.llm.chat(messages, max_new_tokens=300, enable_thinking=False)
        parsed = extract_json(raw) or {}
        sufficient = bool(parsed.get("sufficient"))
        missing = None
        if not sufficient:
            value = parsed.get("missing_evidence_analysis")
            if isinstance(value, str) and value.strip():
                missing = value.strip()
        return DirectSufficiencyResult(
            label="SUFFICIENT" if sufficient else "INSUFFICIENT",
            rubric_criteria_scores={},
            rubric_score=1.0 if sufficient else 0.0,
            missing_evidence_analysis=missing,
        ).to_dict()
