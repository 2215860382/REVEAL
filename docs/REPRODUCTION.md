# Reproduction guide

This guide describes prospective, authorized runs, not a historical-result audit or a complete reproduction of the paper. The model-free tests use synthetic fixtures/fake clients; neither they nor a fresh archive extraction validate a new GPU stack, inference, benchmark results, historical seeds or run counts. Read [METHOD.md](../METHOD.md), especially the visual-route difference: retrieval-round keyframes are not accumulated; conditional original-video frames can be added **after** verification. Disabling that route does not restore the paper protocol or establish equivalence.

## Environment and services

Follow the clean-venv installation in the [README](../README.md): install machine-compatible PyTorch/torchvision first, then `requirements.txt`; install `ffmpeg` and `ffprobe` separately. Torch is imported even by API-mode clients. The requirements are an inventory, not a validated joint GPU lockfile. Model weights and services must be obtained and tested separately; vLLM belongs in a compatible separate environment. Never put credentials or private video paths in committed files, commands, logs or reports.

The manuscript reports Ubuntu 24.04/kernel 6.17, Xeon Platinum 8558 (192 cores), 818 GB RAM, RTX PRO 6000 Blackwell 96 GB, driver 580/CUDA 13, Python 3.11, vLLM 0.20, PyTorch 2.11 CUDA 12.8, transformers 5.7, sentence-transformers 5.4 and FlagEmbedding 1.4. These are manuscript reports, **not** a validated installation here. Record actual client and server settings using, for example:

```bash
python tools/capture_environment.py --purpose new-experiment --out outputs/environment/client-run01.json
```

The snapshot is current-host evidence only; it does not prove a successful run. Preserve run commands, config, input manifest, code version, model revisions, server options, actual seeds, outputs/sidecars, allocation, usage and failure notes. Temperature zero does not guarantee determinism. The evaluation CLI has no seed option. `construct_targettime_pairs.py --seed` defaults to 17 and uses a per-question RNG for negative sampling; `sample_chains.py` parses `--seed` but does not use it.

The planner/verifier/answerer/captioner use OpenAI-compatible APIs; supply the **served model ID**, not necessarily the checkpoint path. An illustrative, unvalidated server command in its own prepared environment is:

```bash
vllm serve ./models/Qwen3.5-27B --served-model-name REVEAL-backbone --host 127.0.0.1 --port 8000
```

Use a compatible multimodal checkpoint and deployment. For BGE-M3/SigLIP embeddings, an optional local service can be started after installing the selected model stack (the optional backends and server are commented out in the unified requirements):

```bash
python -m pip install FlagEmbedding sentence-transformers uvicorn
python scripts/start_embed_server.py --bge-model ./models/bge-m3 \
  --siglip-model ./models/siglip-large-patch16-384 \
  --bge-device cuda:0 --siglip-device cuda:0 --image-root ./outputs/memory
```

Default endpoint: `http://127.0.0.1:9000`. Routes are `POST /bge/encode` and `/siglip/encode_text` with `{"texts":["..."]}`, `/siglip/encode_images` with `{"paths":["..."]}`; responses contain `{"vectors":[[...]]}`. `GET /health` reports availability. Image paths must share the client/server filesystem and resolve inside explicit `--image-root` directories; escaping symlinks are rejected. The service is loopback-only by default and unauthenticated; remote binding needs `--allow-remote` and independent access controls. If the builder uses SigLIP over HTTP, allow its **private shared** `TMPDIR` as another image root for temporary frames. Local encoders are alternatives where supported. Real model loading/inference is not validated here.

## Data, configs and matching inputs

Get videos, annotations, subtitles and checkpoints from their official distributors under their own access, consent and license terms. Copy a template from `configs/examples/` and edit paths locally; relative paths resolve from the repository root. These are current loader contracts, not an independent audit of upstream versions:

| Benchmark | Inputs expected by loader | Paper setting / caveat |
|---|---|---|
| Video-MME-L | `parquet_path`: `videoID`, `duration`, `domain`, `question_id`, `task_type`, `question`, `options`, `answer`; `video_dir/{videoID}.mp4` | `[long]`, 900 questions/300 videos. Loader does not skip missing videos; inspector checks paths. |
| LVBench | `meta_path` JSONL: `key`, `video_info`, `qa`; each QA has `question` with `(A)` options, `answer`, optional `question_type`; `video_dir/{key}.mp4` | 1,267 questions/86 videos in paper. Loader skips missing videos before assigning `sample_idx`. |
| LongVideoBench | `bench_root/lvb_val.json`: `video_id`, `video_path`, `question`, `candidates`, `correct_choice`, optional `duration`, `question_category`, `level`; `video_path` relative to `video_dir` | `duration_groups: null` for full validation: 1,337 questions/753 videos. Missing videos/malformed choices skipped. |
| EgoLifeQA | `bench_root/EgoLifeQA/EgoLifeQA_{PERSON}.json`: `question`, `choice_a`–`choice_d`, letter `answer`, `type`, `query_time`, `target_time`; stream in `video_dir/{PERSON}` | A1: 500 questions; builder separately needs `benchmark.egolife_root`. |
| Ego-R1 | `bench_root/manual-benchmark/{PERSON}.json` and/or `gemini-benchmark/{PERSON}.json`, same QA schema | `egor1.yaml` is A1/manual only; `egor1_full.yaml` targets both splits, six people/300 questions and requires authorized streams and banks. |

Build EgoLife-family memory with `egolife.yaml`, then evaluate Ego-R1 using its QA config and that bank. `filter_people` filters QA, not builder streams: use `EXTRA_BUILD_ARGS='--people A1_JAKE'` for an A1-only build. EgoLife clips under `{egolife_root}/{PERSON}` use `DAY{n}_{PERSON}_{HHMMSSFF}.mp4`; `FF` is interpreted as centiseconds on a DAY1-anchored timeline. Transcripts are `EgoLifeCap/Transcript/{PERSON}/{PERSON}_DAY{n}_{HHMMSSFF}.srt`.

The standard video builder reads aligned SRTs at `benchmark.subtitle_dir/{video_id}.srt`; it does not perform ASR or convert subtitle formats. Video-MME's null subtitle template is a subtitle-free diagnostic, not the subtitle-conditioned paper setting. The historical LongVideoBench converter/schema were unavailable. A new `scripts/lvb_json2srt.py` accepts only an explicitly selected Whisper `segments[{start,end,text}]` layout in seconds; verify that your authorized release has that schema before use. Unknown layouts/units are rejected; no timestamp offsets are guessed. Otherwise use independently verified aligned SRTs or label the run subtitle-free.

Before comparing methods, pin the **same loaded identities**, not merely counts. LVBench and LongVideoBench skip unavailable videos; counts cannot prove historical subset identity. For an edited LVBench config:

```bash
CONFIG=/tmp/reveal-lvbench-local.yaml
python tools/inspect_dataset.py --config "$CONFIG" --out outputs/manifests/lvbench.json \
  --expect-questions 1267 --expect-videos 86
# On a different deployment, compare against the original manifest:
python tools/inspect_dataset.py --config "$CONFIG" --out outputs/manifests/lvbench-other.json \
  --compare outputs/manifests/lvbench.json
# Only with authorized full Ego-R1 inputs and locally edited paths:
python tools/inspect_dataset.py --config /tmp/reveal-egor1-full-local.yaml \
  --out outputs/manifests/egor1-full.json --expect-questions 300 --expect-videos 6
```

The inspector uses actual loaders without GPU inference and hashes loaded question identities and metadata, not raw questions/paths. It checks path existence, not decoding, complete streams or historical identity. Keep the original authorized video-ID set and metadata across methods; positional `sample_idx` alone is unsafe. Gold answers are for offline construction or scoring, not online test evidence. Never tune the shared paper rubric on evaluation benchmarks.

## Three stages

Examples run from the repository root after editing the config and provisioning endpoints; paths and model IDs are placeholders. Stage 1 can be expensive. Mainline defaults: `K=3`, `tau=0.7`, adjacent grouping `theta=0.8`, `min` sufficiency aggregation, fixed 306-criterion pool, per-query top-8 and L1/L2/L3 caps 8/4/2.

```bash
CONFIG=/tmp/reveal-lvbench-local.yaml
MEM=outputs/memory/lvbench-new
API_MODEL=REVEAL-backbone
API_URL=http://localhost:8000
EMBED_API_URL=http://localhost:9000
SIGLIP_MODEL=./models/siglip-large-patch16-384

# 1. Offline memory; uses local SigLIP and the BGE service here.
CONFIG="$CONFIG" MEM="$MEM" API_URL="$API_URL" API_MODEL="$API_MODEL" \
  EMBED_API_URL="$EMBED_API_URL" SIGLIP_MODEL="$SIGLIP_MODEL" \
  THETA=0.8 GROUP_MODE=adjacent bash scripts/run_build.sh

# 2. OPTIONAL development construction: select pairs -> refine -> score.
# Use an authorized development dataset/config/bank, NOT an evaluation split.
CONFIG="$DEV_CONFIG" MEM="$DEV_MEM" EMBED_API_URL="$EMBED_API_URL" \
  VLM_API_URL="$API_URL" LLM_API_URL="$API_URL" API_MODEL="$API_MODEL" \
  PAIRS_OUT=outputs/rubric/dev-pairs.jsonl RUBRIC_OUT=outputs/rubric/dev-rubric.yaml \
  NO_IMAGES=1 bash scripts/run_rubric.sh

# 3. Mainline evaluation uses the fixed library, not the development example.
CONFIG="$CONFIG" MEM="$MEM" VLM_API_URL="$API_URL" LLM_API_URL="$API_URL" \
  API_MODEL="$API_MODEL" EMBED_API_URL="$EMBED_API_URL" \
  RUBRIC_PATH=outputs/rubric/rubric_library.yaml MAX_ITER=3 \
  REVEAL_SUFFICIENCY_AGG=min REVEAL_SUFFICIENT_THRESHOLD=0.7 \
  OUT=outputs/results/lvbench-new/run01.jsonl bash scripts/run_eval.sh
```

Set `DEV_CONFIG` and `DEV_MEM` to real development inputs before stage 2. It has no VideoMarathon raw loader or historical induction/search orchestration; do not claim a new development run reconstructs them. `run_rubric.sh` defaults to the **fixed library output path** if `RUBRIC_OUT` is omitted: set a separate path and avoid `FORCE=1` unless intentional. `RESUME=1` and `FORCE=1` are incompatible. Selection writes diagnostics plus `<PAIRS_OUT base>_chains.jsonl` and `_pairs.jsonl`; scoring writes `.scores.jsonl` and `.crit.jsonl`. `NO_IMAGES=1` is text-only; multimodal scoring requires the memory bank and is a diagnostic. `SKIP_SELECT=1` reuses specified `CHAINS`/`PAIRS`; `SKIP_SCORE=1` stops after refinement. `RUBRIC_IN` continues refinement; no automatic frontier selection/consolidation is provided. See stage scripts' `--help` for workers, caps and overrides.

## Normalized construction inputs

Chain JSONL, one evidence chain per line (IDs must match the pairs):

```json
{"sample_idx":12,"video_id":"v","question_type":"type","chain_id":"12:gold","quality":"sufficient","source":"gold","evidence":[{"chunk_id":100,"start_time":12.0,"end_time":30.0,"text":"..."}],"notes":"","sufficient":true,"sufficient_votes":"1/1","topk":null,"config":"gold","n_chunks":1}
```

Pair JSONL, one weaker-to-stronger comparison per line:

```json
{"sample_idx":12,"video_id":"v","question_type":"type","pair_id":"12:mislead->12:gold","weaker_chain_id":"12:mislead","stronger_chain_id":"12:gold","pair_type":"mislead_vs_gold"}
```

Refinement/scoring consume `evidence[*].text` and join each pair's `sample_idx` against the configured dataset loader to obtain the question/options and, where needed, the gold answer. The pairs do not carry these question fields and are not a standalone raw-dataset adapter; the matching config and loader are still required. `select_gold_mislead.py` selects decisive versus misleading evidence subject to closed-book conditions; `construct_targettime_pairs.py` is an EgoLife-family structural alternative, not an oracle-calibration runner. `sample_chains.py` writes labeled chains only, not pairs. Refinement writes `general` and `templates.<question_type>` sections with `rubric_criteria`, `scoring_rule`, `sufficient_threshold`; criteria include `name`, `description`, `score_1`, `score_half`, `score_0`, `weight`, `failure_repair_action`. See `schema.py` and `rubric_io.py` for the implementation.

## Component, Direct and budget diagnostics

Component arms `experiments.ablations.{base,iter,offline,online}` use the shared evaluation harness; e.g.:

```bash
PYTHONPATH=. python -m experiments.ablations.base --config "$CONFIG" --memory-dir "$MEM" \
  --vlm-api-url "$API_URL" --llm-api-url "$API_URL" \
  --vlm-api-model "$API_MODEL" --llm-api-model "$API_MODEL" \
  --embed-api-url "$EMBED_API_URL" \
  --pipeline-name ablation_base --out outputs/results/lvbench-new/base.jsonl
CONFIG="$CONFIG" MEM="$MEM" VLM_API_URL="$API_URL" LLM_API_URL="$API_URL" \
  API_MODEL="$API_MODEL" EMBED_API_URL="$EMBED_API_URL" \
  OUT=outputs/results/lvbench-new/direct.jsonl bash scripts/run_eval_direct.sh
```

The separately named Direct diagnostic does not load rubric content; shared relevance reranking reads question/options/evidence only. Its historical `M_direct` call/token budget equivalence is **not established**. `DIRECT_RERANK=0` is a separate rerank ablation. Use distinct pipeline names and result paths for every variant to avoid resume/metadata collisions.

For the mainline `run_eval.sh`, budget variables (CLI equivalents in parentheses) are `FINAL_TOP_K` (`--final-top-k`, default 8), `COARSE_TOP_K` (`--coarse-top-k`, default `max(8, final_top_k)`), `L1_POOL_CAP` (8), `L2_CAP` (4), `L3_CAP` (2), and `RUBRIC_RERANK=0` (`--no-rubric-rerank`, default on). Top-k applies per query/scan, **not per question**. With L2/L3, merged candidate pool is capped at L1+L2+L3 (default 14); increasing top-k alone above that cap cannot add evidence. Single-pool retrieval is limited by coarse-top-k. Budget env vars require explicit `OUT`; keep budgets fixed when comparing rerank variants. Named component arms keep their own layer caps and reject unsupported explicit mainline cap flags. This interface is not the paper's complete no-verification volume sweep.

## Analyze actual outputs

```bash
python tools/analyze_results.py summary outputs/results/lvbench-new/run01.jsonl \
  --json-out outputs/results/lvbench-new/summary.json
# Only genuinely independent comparable runs:
python tools/analyze_results.py repeats --benchmark LVBench --run r1=RUN1.jsonl --run r2=RUN2.jsonl
# Only actual scored pairs, at the fixed paper threshold:
python tools/analyze_results.py pairs SCORE_JSONL --tau 0.7
```

`summary` reports accuracy over all records (including errors/missing predictions as incorrect) separately from accuracy over scored records, actual types, iterations, final verdicts, active criteria, missing fields and latency. The `2 + 2*rounds` calls formula is an **estimate**, not measured or billed calls; summed per-question latency is not parallel wall-clock, GPU-hours or tokens. Duplicate `sample_idx` is an error by default; inspect before explicitly selecting a duplicate policy. `repeats` requires explicitly named nonidentical run files and comparable question IDs/content; mismatches are not aggregated. `pairs` excludes missing/nonfinite scores and defines separation as `strong_score >= tau > weak_score`. Do not substitute `score_pairs.py`'s best-threshold sweep for fixed `tau=0.7`. No historic runs, statistical significance, token counts or GPU costs are reconstructed.

## Per-experiment execution and analysis inventory

The authors have confirmed GitHub release **at formal paper publication** and
applied the [MIT License](../LICENSE), Copyright (c) 2026 Caijun Yan. Experiment
coverage remains partial. “New executable” below means implemented and model-free tested, not a
historical rerun or proof that an unspecified old protocol has been recovered.

| Paper item | Execution | Analysis | Coverage / remaining condition |
|---|---|---|---|
| Table 1: REVEAL on five benchmarks | Existing build/eval scripts and templates | `analyze_results.py summary` | Implemented; full Ego-R1 needs authorized six-person inputs; subtitles and conditional visual route require protocol review. |
| Table 1: external/commercial baselines | Official sources / preflight under `configs/baselines/` | Normalized outputs can use the common accuracy tools | Partial: preflight is not an implementation. Several shared-backbone, dataset/output adapters and exact upstream commands remain unavailable/unverified. |
| Table 2: four component arms | `experiments.ablations.{base,iter,offline,online}` | `summary`, `analyze_studies.py paired` | Implemented, with distinct result paths. |
| Table 2: induced rubric / Direct / Principle | Mainline and Direct diagnostic | Fixed-tau `analyze_results.py pairs`, `paired` | Partial: full original Principle YAML/prompt/boundaries/weights missing; historical Direct matched-call protocol not established. |
| Sec. 4.4: shared pool / active criteria | Fixed supplied 306-criterion pool across configs | `summary` active-criterion counts | Implemented for new runs; no pool re-tuning on evaluation benchmarks. |
| Sec. 4.4: no-verification evidence volume | New `experiments/evidence_volume.py` | `analyze_studies.py compare` | New executable k sweep; k is global per question. Original exact query/ranking/selection settings unconfirmed. |
| Sec. 4.4: oracle calibration | New `experiments/oracle_calibration.py` | `tools/analyze_oracle.py` | New executable caption/caption+frame arms, fixed baseline groups. Original annotation/target-time-to-oracle extraction still missing. |
| Sec. 4.4: per-type verification gains | Existing unverified/mainline runs | New `analyze_studies.py paired` | Strictly paired per-type and overall percentage-point deltas, no significance claim. |
| App. B.4: rubric construction/refinement | Existing select/refine/score plus explicit normalized-development adapter | Fixed-tau pair separation and error frontier | Partial: new user field mapping and exact consolidation are not the original raw adapter, semantic clustering/merging or historical construction protocol. |
| App. B.5: hyperparameter selection | New explicit development-only K/tau grid executor | Saved run summaries; selection must use actual development results | Partial: theta-specific banks must be built/configured explicitly; no unknown historical theta grid, split or stopping/selection rule is invented. |
| App. B.7: runtime / GPU-h / tokens | New `measure_run.py`, opt-in usage hooks in online clients, offline caption API and rubric router | Usage summaries, measured command wall time, declared allocation-hours | New measurement support only. Failed/retried calls, missing usage and external clients/servers are not a complete billing meter. |
| App. B.7: rounds distribution / calls | Existing `trace_iters` | `summary` | Actual rounds; `2+2*rounds` is still a formula estimate, distinct from observed successful responses. |
| App. C: qualitative case | Existing execution traces | New `analyze_studies.py trace` | Exports real records; does not fabricate/reselect an original case or regenerate paper figures. |

Model weights, restricted data and old run logs need not be mislabeled as source
code. No historical-result provenance audit or full GPU rerun is performed here.
Synthetic tests do not establish paper-number reproduction.

## New execution recipes

### Explicit development data and rubric workflow

`configs/examples/normalized_development.yaml` is a **new adapter contract**, not
an asserted official VideoMarathon schema. Its `role: development` and
`source_dataset` are mandatory. Input JSONL fields are:

```json
{"sample_idx":0,"question_id":"development-q0","video_id":"v0","question_type":"Counting","question":"How many objects?","candidates":["one","two"],"answer_index":1,"video_path":"videos/v0.mp4"}
```

Provide a YAML field map from each canonical field to a source key (or list of
nested keys); do not guess unknown raw fields. `answer_index` maps to the raw
answer field and `--answer-format` explicitly selects index/letter/exact text.
`sample_idx` must map to a source ID unless `--assign-indices` is explicitly used.
The configured loader is shared by memory building, pair selection/refinement,
evaluation and input inspection. Unknown schema, duplicate IDs, conflicting video
paths and evaluation-role configurations are rejected.

```bash
python tools/development_workflow.py normalize --input RAW.jsonl --input-format jsonl \
  --field-map FIELD_MAP.yaml --answer-format index --out outputs/development/questions.jsonl
python tools/development_workflow.py split --questions outputs/development/questions.jsonl \
  --out-dir outputs/development/split01 --heldout-fraction 0.2 --seed 17 \
  --exclude-manifest outputs/manifests/lvbench.json
# Repeat --exclude-manifest for every available evaluation input manifest.
```

The fraction/seed are new explicit defaults, not historical split claims.
Here `train` is the rubric-proposer working split, not model-weight training.
Create separate development configs pointing at train/heldout JSONL. Run the
existing build and rubric stages with those configs and the correct banks.
Do not refine on final-report heldout cases and then present them as untouched.
A separate development-feedback split is needed if it drives iterative updates.

```bash
python tools/development_workflow.py consolidate --rubric NEW_TYPE_RUBRICS.yaml \
  --tau 0.7 --out outputs/rubric/new_exact_pool.yaml
python tools/development_workflow.py frontier --pairs DEV_PAIRS.jsonl \
  --scores DEV_SCORES.jsonl --tau 0.7 --out outputs/development/frontier.jsonl
python tools/development_workflow.py search --config LOCAL_DEV_CONFIG.yaml \
  --memory-dir outputs/memory/development --rubric outputs/rubric/new_exact_pool.yaml \
  --out-dir outputs/results/development/grid01 --k 1 2 3 4 5 --tau 0.6 0.7 0.8 0.85 0.9 \
  --theta 0.8 --api-url http://localhost:8000 --api-model REVEAL-backbone \
  --embed-api-url http://localhost:9000
# Search prints a plan; add --execute only for an authorized model run.
```

Consolidation removes **exact duplicate definitions only**, rejects same-name
conflicts and normalizes supplied positive weights globally. It does not invent
semantic clustering thresholds, learned weights or the original 306-pool process.
Search holds the explicitly declared bank theta fixed; that declaration is not
an automatic check of bank construction. Other theta settings need independently
built banks, not relabeling the same memory. Do not infer an old optimum from the
new code or tune on the five evaluation benchmarks.

### Evidence volume and per-type/trace analysis

```bash
python experiments/evidence_volume.py --config configs/studies/evidence_volume.yaml \
  --memory-dir outputs/memory/lvbench --k 8,16,32,64,128 --strategy question
# Plan only; supply a new --out-dir, model/embedding options and --execute to run.
python tools/analyze_studies.py compare --run k8=RUN_K8.jsonl --run k16=RUN_K16.jsonl
python tools/analyze_studies.py paired --before BEFORE.jsonl --after AFTER.jsonl
python tools/analyze_studies.py trace RUN.jsonl --out outputs/analysis/trace.jsonl
```

The query policy (`question` or mainline round-0 `decompose`), pool caps, dedup,
actual evidence count and global k are recorded. This runner has no verifier or
rubric; it is not assumed to match the historical Figure's undisclosed ordering.
Paired comparisons reject changed identities/content/types and, when present,
conflicting gold labels. Trace files can contain licensed/private dataset text;
keep them outside public uploads unless separately authorized.

### Oracle calibration

```bash
python experiments/oracle_calibration.py --config configs/studies/oracle_calibration.yaml
# Preflight only. --execute initializes the answer model; use a fresh --out.
python tools/analyze_oracle.py ORACLE_RESULTS.jsonl --baseline BASELINE.jsonl
```

Oracle input is one row per baseline `(video_id, sample_idx)`, with identical
`question`/`candidates`, independent `captions`, `frame_paths`, `oracle_source` and
`target_time`. Do not insert the gold option into captions or substitute retrieved
memory. A caption equal to the answer is only a warning: legitimate annotations
can be that short, and equality is not proof of leakage. Gold fields are never
passed to the answerer. Nonempty readable frames are required by the frame arm.
Groups stay fixed from the baseline final verdict; missing/failed cases and paired
coverage are explicit. The original gold-annotation extractor, upstream time
schema and frame-selection settings are not guessed by this runner.

### Subtitle conversion and future cost measurement

```bash
python scripts/lvb_json2srt.py --input VIDEO_en.json --out VIDEO.srt \
  --format whisper-segments --time-unit seconds
python tools/measure_run.py --out outputs/cost/new-run.json --label new-run \
  --allocated-gpus 1 --usage-log outputs/cost/new-run.usage.jsonl \
  -- python -m experiments.reveal_27b --config LOCAL_CONFIG.yaml
# Plan only. Add --execute and the actual evaluation arguments to run.
python tools/measure_run.py --summarize-usage outputs/cost/new-run.usage.jsonl
```

Measure the complete build+inference scope or record each phase separately.
`--allocated-gpus` is a caller declaration of dedicated allocation throughout the
wrapped interval, **not** GPU discovery/utilization or remote-server accounting.
Without it GPU-hours are null. Token hooks are off unless `REVEAL_USAGE_LOG` is
set (the wrapper sets it only for an explicitly selected usage file). Logs contain
only token counts and operation/event IDs, no prompts/answers/URLs. They count
successful parsed responses, not retries/all attempts, billing or uninstrumented
external clients. Missing token usage remains null and missing coverage is shown;
logging failure warns without changing returned answers. Do not derive the old
paper GPU-hours/tokens from these new tools.

## External baseline sources and protocol preflight

`configs/baselines/sources.yaml` records observed bibliographic/project evidence;
unverified repository/command fields remain null. `protocol.yaml` describes the
same-question-set, checkpoint and common-backbone requirements. The checker is a
local preflight, not an automatic clone/install/model runner:

```bash
python tools/check_external_baselines.py --help
```

Use each official implementation under its own license/environment. The paper
uses the same Qwen3.5-27B for modular baselines except M3-Agent's released trained
checkpoint. Standalone/direct video models and commercial APIs need their own
actual input/version protocol. Required dataset/memory/output adapters must be
implemented or recovered rather than replaced by REVEAL's own algorithm. Missing
adapters or unverified commands remain visible blockers, not successful preflights.

### Observed upstream routes (not the missing paper adapters)

| Baseline | Verified source | Upstream route / paper-specific limitation |
|---|---|---|
| Video-RAG | [official repo](https://github.com/Leon1207/Video-RAG-master) | Separate LLaVA-NeXT and APE environments; `python demo/ape_service.py`, then `python vidrag_pipeline.py`. Default LLaVA-Video-7B; Qwen3.5 model/input adapter still needed. |
| HippoRAG 2 | [official repo](https://github.com/OSU-NLP-Group/HippoRAG) | `pip install hipporag`; `python examples/demo_openai.py`. Text system: video-to-text/time-evidence and benchmark adapters remain needed. |
| Vgent | [official repo](https://github.com/xiaoqian-shen/Vgent) | Python 3.11, project requirements, graph build then `torchrun -m vgent_rag` (full verified launch arguments in sources YAML). Official `lvb` means LongVideoBench, not LVBench; Qwen3.5/task adapters still needed. |
| M3-Agent | [official repo](https://github.com/bytedance-seed/m3-agent) | `bash setup.sh`, released checkpoint, memory graph and control stages. Original M3-Bench/open-ended scoring is not the five-benchmark multiple-choice adapter. |
| VideoLucy | [official repo](https://github.com/Zplusdragon/VideoLucy) | Upstream `python demo.py`; default Qwen2.5-VL-7B/DeepSeek-R1. Model and benchmark evaluation adapters remain needed; a downloader install command is not a full environment specification. |
| WorldMM | [official repo](https://github.com/wgcyeo/WorldMM) | `script/1_setup.sh` through `4_eval.sh`; documented GPT model route differs from the shared Qwen3.5 protocol. Additional tasks and checkpoint adapters remain missing. |
| Video-RTS | [official repo](https://github.com/Ziyang412/Video-RTS) | Python 3.11/setup, supplied checkpoint, edit evaluation inputs, `bash src/video_rts_eval.sh`, `python src/cal_results_acc.py`; identity/manifest adaptation still needed. |
| Qwen3-VL / Qwen3.5 | [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [Qwen3.5](https://github.com/QwenLM/Qwen3.5) | Official model sources available; some observed serving examples are different sizes, so no guessed paper-size command is substituted. Standalone full-video sampling/prompt/output adapter is missing. |
| Gemini 2.5 Pro / GPT-5 | Technical report/system-card evidence in sources YAML | Authorized service, exact model snapshot and native/gateway video-input protocol required; unobserved API IDs/commands remain null. |

`Direct-sufficiency` is a retrieval/memory diagnostic, **not** the Table 1
standalone video-model baseline. An OpenAI-compatible client alone does not
implement the reported 1-fps/at-most-768-frame standalone protocol.

```bash
python tools/check_external_baselines.py --method video_rts \
  --checkout video_rts=./external/Video-RTS --env video_rts=ENVIRONMENT.json \
  --model video_rts=YOUR_RELEASED_CHECKPOINT \
  --manifest outputs/manifests/lvbench.json \
  --reference-manifest outputs/manifests/lvbench-reference.json \
  --out outputs/analysis/video-rts-preflight.json
```

This does not run the upstream commands. Exit 1 identifies blockers, exit 2 an
input/configuration error; missing adapters cannot be turned into a pass by
merely supplying a checkout. Use separate environments per baseline, not the
REVEAL requirements as a universal baseline lockfile. Official dependency/model
licenses remain separate; no third-party implementations or weights are vendored.
