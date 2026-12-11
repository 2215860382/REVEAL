"""Diagnostic Direct-sufficiency arm — a future comparison entrypoint, not REVEAL.

This module wires the independently extracted
:class:`experiments.verifier_sources.DirectSufficiencyVerifier` (historical
holistic binary sufficiency prompt, no rubric) into the *current* evaluation
loop. It is deliberately named ``direct_sufficiency`` and its default result
file is ``direct_sufficiency.jsonl`` so it can never be mistaken for the paper
mainline (``reveal_27b``).

What is shared with the mainline
--------------------------------
Retrieval, planner, online memory, keyframe routing, the answerer, and the
final evidence rerank (``_rerank_by_relevance``) are unchanged. That shared
rerank prompt consumes only the question, options, and evidence text and never
reads rubric criteria, so keeping it leaves no rubric residue. This arm is
therefore rubric-content-free, but it is still a **diagnostic
Direct-sufficiency arm**: reusing the current planner/answer/rerank scaffolding
means its LLM-call/token budget is not claimed to match the historical
``M_direct`` arm.

What is not used
----------------
The loop receives an explicit rubric sentinel, so the runtime rubric YAML is
not loaded, not parsed, and not sent to any model. ``tests/test_verifier_sources.py``
still covers the extracted prompt/contract. Matching this arm to the paper's
``M_direct`` row is not established here, and no historical numbers are
reproduced or claimed.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.verifier_sources import DirectSufficiencyVerifier

PIPELINE_NAME = "direct_sufficiency"
DEFAULT_OUT_NAME = "direct_sufficiency.jsonl"

#: Passed to ``run_reveal(rubric=...)`` so the loop skips ``get_rubric_dict``.
#: The verifier adapter below ignores it; it is a sentinel, not a rubric.
DIRECT_NO_RUBRIC_SENTINEL: dict[str, Any] = {
    "_direct_sufficiency_no_rubric": True,
    "source": "diagnostic_direct_binary_no_rubric",
}


class DirectSufficiencyPipelineVerifier:
    """Adapt the extracted direct verifier to ``run_reveal``'s call contract.

    ``run_reveal`` calls ``verify(question, candidates, evidence_texts, rubric,
    keyframe_images=...)``. The direct source has no rubric argument; this
    adapter accepts it, ignores it, and marks the trace with
    ``rubric_used=False``.
    """

    source = DirectSufficiencyVerifier.source
    rubric_used = False

    def __init__(self, llm):
        self._direct = DirectSufficiencyVerifier(llm)

    def verify(
        self,
        question: str,
        candidates: Sequence[str],
        evidence_texts: Sequence[str],
        rubric: Any = None,
        keyframe_images=(),
    ) -> dict[str, Any]:
        result = self._direct.verify(
            question, candidates, evidence_texts, keyframe_images=keyframe_images
        )
        result["rubric_used"] = False
        result["verifier_source"] = self.source
        return result


def make_direct_pipeline(run_reveal_fn=None):
    """Return a ``reveal_27b.main``-compatible pipeline using the direct verifier.

    ``run_reveal_fn`` is injectable for model-free tests; it defaults to
    ``experiments.core.reveal.run_reveal``.
    """
    if run_reveal_fn is None:
        from experiments.core.reveal import run_reveal as run_reveal_fn

    def direct_pipeline(question, candidates, bank, embedder, answerer, llm, **kwargs):
        verifier_llm = kwargs.pop("verifier_llm", None)
        kwargs.pop("rubric", None)  # never let a caller's rubric leak in
        verifier = DirectSufficiencyPipelineVerifier(verifier_llm or llm)
        return run_reveal_fn(
            question,
            candidates,
            bank,
            embedder,
            answerer,
            llm,
            verifier=verifier,
            rubric=DIRECT_NO_RUBRIC_SENTINEL,
            **kwargs,
        )

    return direct_pipeline


def main() -> None:
    from experiments.reveal_27b import main as run_main

    run_main(
        run_pipeline=make_direct_pipeline(),
        default_pipeline_name=PIPELINE_NAME,
        default_out_name=DEFAULT_OUT_NAME,
        metadata_overrides={
            "rubric_used": False,
            "rubric_path": None,
            "rubric_sha1": None,
            "verifier_source": DirectSufficiencyVerifier.source,
            "mode": "diagnostic_direct_sufficiency",
        },
    )


if __name__ == "__main__":
    main()
