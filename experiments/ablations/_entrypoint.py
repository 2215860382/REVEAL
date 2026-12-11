"""Shared CLI plumbing for named ablation arms."""
from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


_RESET_ENV = {
    "REVEAL_UNIFIED_ONLINE": "0",
    "REVEAL_UNIFIED_OFFLINE": "0",
}


def ablation_metadata_overrides(env: Mapping[str, str] | None = None) -> dict:
    """Truthful sidecar fields for the verifier-free controller arms.

    These arms never load a rubric and never run the shared evidence rerank, so
    recording the harness defaults (``rubric_used=True``, rerank on) would be
    wrong. Layer caps come from the arm's ``REVEAL_MP_*`` environment, not from
    the mainline budget CLI.
    """
    values = dict(env or {})
    def cap(name: str, default: int) -> int:
        return int(values.get(name, os.environ.get(name, str(default))))
    return {
        "rubric_used": False,
        "rubric_path": None,
        "rubric_sha1": None,
        "rubric_rerank": False,
        "rubric_rerank_prompt_inputs": None,
        "verifier_source": "ablation_unified_controller_no_verifier",
        "l1_pool_cap": cap("REVEAL_MP_L1_CAP", 8),
        "l2_cap": cap("REVEAL_MP_L2_CAP", 4),
        "l3_cap": cap("REVEAL_MP_L3_CAP", 2),
    }


def run_arm(
    env: Mapping[str, str],
    *,
    default_max_iter: int,
    controller_prompt: str | None = None,
    fixed_max_iter: int | None = None,
) -> None:
    """Run one reproducible arm while leaving dataset arguments on the CLI."""
    os.environ.update(_RESET_ENV)
    os.environ.update(env)
    if fixed_max_iter is not None:
        if "--max-iter" in sys.argv:
            index = sys.argv.index("--max-iter")
            sys.argv[index + 1] = str(fixed_max_iter)
        else:
            sys.argv.extend(["--max-iter", str(fixed_max_iter)])
    elif "--max-iter" not in sys.argv:
        sys.argv.extend(["--max-iter", str(default_max_iter)])

    from experiments.ablations import _pipeline
    from experiments.reveal_27b import main

    if controller_prompt is not None:
        _pipeline.set_offline_controller_prompt(controller_prompt)
    main(
        run_pipeline=_pipeline.run_reveal,
        metadata_overrides=ablation_metadata_overrides(os.environ),
    )
