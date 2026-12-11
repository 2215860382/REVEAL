# METHOD.md — paper section to code map

This file maps the method described in the paper to the implementation in this
preparation copy. It intentionally does not restate or re-derive the paper's
reported numbers, ablation values, run counts, or search outcomes. Those remain
paper results; see [Reproduction](docs/REPRODUCTION.md) for the release-scope caveat.

## 3.1 Offline–online memory framework

| Paper component | Implementation | Notes |
|-----------------|----------------|-------|
| Similarity-grouped L1 memory | `src/build_memory/build_single_similarity.py` | 1 fps extraction → blank/blur filtering → SigLIP adjacent-frame cosine grouping (default `theta=0.8`, `group_mode=adjacent`) → per-chunk VLM caption → BGE-M3 text vectors. Writes a legacy `{video_id}/` bank with `narrative.json`, `vectors.npz`, keyframes, and raw frames. |
| L2 event timelines / L3 global narratives | `src/build_memory/build_multilayer.py` | Groups L1 chunks into L2/L3 windows and summarizes them with the LLM; invoked from the L1 CLI with `--emit-multilayer`, or from `scripts/run_build.sh` with `EMIT_MULTILAYER=1` (default). |
| Bank loading across formats | `src/build_memory/core/bank_loader.py` | Accepts single-file, legacy directory, and pyramid/multilayer layouts; missing upper layers simply yield an L1-only bank. |
| Question-conditioned online memory | `experiments/reveal_27b.py` (`OnlineMemory`) and `experiments/core/reveal.py` | Tracks admitted evidence, attempted queries, retrieval-quality signals, and the verifier's latest missing-evidence analysis. |
| Frame extraction / grouping primitives | `src/build_memory/core/frame_pipeline.py`, `src/build_memory/core/specs.py` | Defaults live in `frame_pipeline.py`; `specs.py` supplies benchmark paths for `--benchmark` builds. The portable entrypoint uses `--config` instead. |

The current frame pipeline disables dHash pre-dedup and per-chunk dedup;
legacy helper functions and constants are retained, but their presence is not
evidence that they are enabled. Grouping defaults are adjacent-frame comparisons at cosine threshold 0.8.
`anchor` grouping remains available with `GROUP_MODE=anchor` for explicit
development configurations but is not the default. Existing banks are not
rebuilt by this preparation copy; changing a default does not rewrite an
already-built bank.

## 3.2 Rubric construction pipeline

The implementation is `src/generate_rubric/construct/contrastive_trace/`.
The runtime default rubric is `outputs/rubric/rubric_library.yaml`; the verifier
and `experiments/reveal_27b.py` load that path unless `REVEAL_RUBRIC_PATH` is set.

| Stage | Module | Input → output |
|-------|--------|----------------|
| Evidence-chain sampling (optional) | `sample_chains.py` | Config + memory bank → labeled `EvidenceChain` JSONL with `sufficient` / `sufficient_votes`. Produces chains, not pairs. |
| Contrastive gold/mislead selection | `select_gold_mislead.py` | Config + memory bank → diagnostic JSONL plus `<out>_chains.jsonl` and `<out>_pairs.jsonl`. Gold evidence is the minimal decisive subset; misleading evidence is a plausible-but-wrong subset. Only questions passing the three closed-book conditions become pairs. |
| Structural target-time pairs (EgoLife family) | `construct_targettime_pairs.py` | Config + memory bank → chains/pairs in the same schema, using each question's `target_time` instead of answerer votes. This is an alternative pair constructor, not the default. |
| Rubric refinement (RTD) | `refine_rubric.py` | `--pairs` + `--chains` (+ optional `--rubric-in`) → rubric YAML. Each pair triggers in-place edit operations on its question type; same-type pairs are serialized, different types run in parallel. |
| Offline pair-separation scoring | `score_pairs.py` | Pairs + chains + rubric → per-pair weak/strong scores, a per-criterion sidecar, and a printed threshold sweep. Optionally loads keyframes for multimodal alignment. |
| Shared helpers | `judge_sufficiency.py`, `oracle_rescue.py`, `retrieval_probe.py`, `rubric_io.py`, `schema.py`, `prompts.py`, `llm.py`, `io.py` | Gold-aware judging, oracle positive rescue, retrieval probes, rubric disk format, record schemas, prompts, and API routing. |

All refinement/scoring stages consume the documented normalized `chains` and
`pairs` JSONL. No verified raw VideoMarathon-specific adapter or original search driver is
included; the new normalized-development input branch is explicit and separate.
Do not describe it as a complete historical VideoMarathon induction release.
Dataset-specific adaptation beyond the supported loaders is out of scope.

## 3.3 Rubric-guided retrieve–verify–answer loop

| Paper component | Implementation | Notes |
|-----------------|----------------|-------|
| Loop controller | `experiments/core/reveal.py` (`run_reveal`) | Iterative plan → retrieve → verify → answer, with timeline scan fallback and query/evidence dedup. |
| CLI / runner | `experiments/reveal_27b.py` | Dataset loading, sample filtering, resume, result JSONL, metadata sidecar, and accuracy reporting. |
| Planner | `src/agents/planner.py` | Uses question/options, timestamps extracted from accumulated evidence, query history, retrieval quality, and missing-evidence feedback; the planner prompt does not reproduce full evidence narratives. Issues semantic queries or uniform timeline scanning. |
| Verifier | `src/agents/verifier.py` | Scores each rubric criterion per option, aggregates to an option score, and thresholds it into sufficient/insufficient. |
| Answerer | `src/agents/answerer.py`, `experiments/core/reveal.py` | Answers from admitted text and any frames routed to it; see visual-route caveat below. |
| Sufficiency aggregation | `src/agents/verifier.py` | `REVEAL_SUFFICIENCY_AGG=min` by default: every option must clear the threshold. `max` is retained only for explicit development comparisons. |
| Retrieval-layer caps | `experiments/core/reveal.py` | L1/L2/L3 caps default to 8/4/2; upper layers are used only when the bank contains them. |

`scripts/run_eval.sh` exports the selected rubric path and the default `min`
aggregation, then invokes `experiments/reveal_27b.py` with explicit memory and
endpoint arguments.

### Visual evidence: current code versus paper

The supplementary material, Additional Implementation Details / Offline and
Online Memory, says the verifier receives narratives and the final answerer
receives frames when needed; it does not specify the current TIME/SHORT routing
rule. In the current `experiments/core/reveal.py` text-retrieval loop,
retrieval-round keyframes are not added; `route_visual_frames` may instead append original-video frames **after**
verification, before answering, for explicit time anchors or short videos.
`REVEAL_VISUAL_ROUTE` defaults to enabled, `REVEAL_VR_SHORT_SEC` to 600;
`NO_KEYFRAMES=1` also prevents the route. The precise conditions for giving
frames to the answerer cannot therefore be verified as paper-equivalent from
that description alone.
`REVEAL_VISUAL_ROUTE=0` disables this extra route but does not restore retrieval-
round keyframes; it is a diagnostic, not proof of paper equivalence. Verify
behavior and author intent before a paper-equivalent claim. Frame extraction can
fail and return no frames; inspect actual outputs for a new run.

## 4.1 Experimental setup

`configs/examples/` contains portable templates for Video-MME, LVBench,
LongVideoBench, EgoLifeQA, and Ego-R1. They use local placeholder paths and no
credentials or internal endpoints. LongVideoBench uses `duration_groups: null`
for the complete 1337-question validation split. The EgoLife quick-start templates pin
`A1_JAKE`; `egor1_full.yaml` specifies six people and requires authorized inputs. Models and datasets are not bundled.

`requirements.txt` describes the Python dependency surface. The shell
entrypoints are the executable interface used by the paper-mainline stages:
`run_build.sh`, `run_rubric.sh`, and `run_eval.sh`.

## 4.3 Ablation study

`experiments/ablations/` contains named component-ablation entrypoints:

- `base.py` — one L1 retrieval then answer.
- `iter.py` — offline controller over L1-only memory.
- `offline.py` — unified retrieval/answer controller over offline memory.
- `online.py` — online-memory controller arm.
- `_entrypoint.py` / `_pipeline.py` — internal shared plumbing, not separate arms.

These entrypoints call `experiments.reveal_27b.main` with an injected pipeline;
they are experiment harnesses, not historical result claims. Reported ablation
numbers remain paper results and are not reproduced by this packaging copy.

## Supplementary crosswalk and boundaries

| Supplementary source | Code or documentation | Boundary |
|---|---|---|
| Additional Details on Datasets | `src/dataloader/`, `configs/examples/`, `docs/REPRODUCTION.md` | Loader support does not establish access or exact paper subset. |
| Additional Implementation Details: Offline and Online Memory / Prompt Details | `src/build_memory/`, `src/agents/`, `experiments/core/reveal.py` | Check visual-route difference above, per-template subtitles, and defaults against the actual bank. |
| Contrastive Rubric Construction Details / Hyperparameter Selection | `src/generate_rubric/construct/contrastive_trace/`, `scripts/run_rubric.sh` | No verified raw VideoMarathon adapter or complete selection/consolidation workflow. |
| Computing Infrastructure / Efficiency and Cost | `docs/REPRODUCTION.md`, `tools/capture_environment.py`, `tools/analyze_results.py` | Paper-reported environment is not a validated current stack; latency is not GPU-hour or token usage. |
| Additional Description on Experiments / Scope and Interpretation | `trace_iters` from `experiments/core/reveal.py`, `docs/REPRODUCTION.md` | Trace inspection is not the original figure reconstruction or evidence of a correctness guarantee. |

## Explicit new diagnostic interfaces (not paper-result reconstruction)

`experiments/direct_sufficiency.py` injects the already extracted holistic
`DirectSufficiencyVerifier` into the current loop with an explicit sentinel
preventing runtime-rubric loading. It has a distinct pipeline/output name and
retains the shared question/options/evidence-only relevance rerank. Retaining
that rerank is not rubric-content leakage. No historical M_direct equivalence
or matched-call result is claimed. CLI retrieval-budget knobs preserve the
mainline defaults and provide future diagnostics, not the paper volume sweep.
See [Reproduction](docs/REPRODUCTION.md).

Nine implementation modules now include `Paper/code correspondence` comments
for Sections 3.1–3.3 / 4.3 and Appendices B.2–B.5. The comments add navigation and
boundaries; executable ASTs were unchanged by that documentation-only edit.
This improves traceability but does not justify claiming every new-method step
has a detailed in-source paper reference.

## Additional experiment execution and analysis support

| Paper location | New implementation | Exact boundary |
|---|---|---|
| Sec. 3.2 / App. B.4–B.5 development inputs | `src/dataloader/development.py`, `tools/development_workflow.py` | Explicit user field mapping, normalized supervised questions, video-disjoint split, fixed-threshold error frontier, exact-only criterion union/weight normalization and K/tau execution plans. Not the original raw VideoMarathon adapter, semantic clustering or historical split/search. |
| Sec. 4.4 evidence volume | `experiments/evidence_volume.py`, `tools/analyze_studies.py` | Verifier-off whole-question k cap; query policy and ordering are explicitly recorded new protocols, not silently equated to the historical Figure. |
| Sec. 4.4 oracle calibration | `experiments/oracle_calibration.py`, `tools/analyze_oracle.py` | Holds baseline final-verdict groups fixed; consumes independently supplied oracle captions/frames. Missing original annotation-to-oracle extraction is not replaced by retrieved memory or gold option text. |
| Sec. 4.4 per-type / App. C trace | `tools/analyze_studies.py paired` / `trace` | Strict question-set/content checks and descriptive deltas; exports actual traces, not recreated historical cases. |
| App. B.7 efficiency | `src/utils/usage.py`, `tools/measure_run.py` | Opt-in successful API-response usage; actual wrapped wall time and user-declared allocation-hours. Not all attempts, billing, remote GPU utilization or historical cost reconstruction. |
| Subtitle preprocessing | `scripts/lvb_json2srt.py` | Explicit Whisper-segments/seconds format only; unknown source layouts rejected, real release-format validation still needed. |
| App. B.1 baselines | `configs/baselines/`, `tools/check_external_baselines.py` | Dependency/protocol preflight, not a replacement for official implementations or missing adapters. |

The five evaluation benchmarks retain their defaults. `normalized_development`
is a separate, development-only optional adapter branch. Existing API return
logic is unchanged by telemetry; with `REVEAL_USAGE_LOG` unset it writes no file.
The runtime 306-criterion pool, core retrieval loop and role prompts are unchanged.
