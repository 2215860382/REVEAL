# REVEAL — rubric-guided evidence sufficiency for long-video QA

REVEAL is a training-free long-video multiple-choice QA agent that builds offline video memory, accumulates question-conditioned evidence and uses a sufficiency rubric to decide whether to retrieve more or answer.

REVEAL experiment code is licensed under the [MIT License](LICENSE), Copyright (c) 2026 Caijun Yan. The authors plan to make it public on GitHub at formal paper publication; this local package has not been uploaded. The runnable implementation covers part of the paper's experiments and is not a verified reproduction of every paper result. Model weights, datasets, memory banks and historical outputs are not included. Regenerate `REVEAL_code.zip` after source changes before distribution.

## Install

Use Python 3.10+ and a clean environment. Install a PyTorch/torchvision build appropriate for your machine **first**, including for API-backed clients; then install the unified dependency inventory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Select and install torch and torchvision for your OS, hardware and CUDA first.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Install `ffmpeg` and `ffprobe` separately and ensure they are on `PATH`. vLLM is optional and should be installed in a separately managed serving environment matched to its torch/CUDA stack. The unified requirements are **not a validated GPU lockfile**. Model-free checks use synthetic fixtures and fake clients; they do not validate a clean GPU installation or reproduce historical results. See [third-party notices](docs/THIRD_PARTY_NOTICES.md) before distributing dependencies or binaries.

## Run

Obtain authorized data, subtitles and model checkpoints; copy and edit a config in `configs/examples/`, start the required model and embedding services, then build memory and evaluate. Optional development rubric construction is the middle stage; normal evaluation uses the supplied fixed 306-criterion pool. The complete commands, input schemas, defaults, diagnostics and limits are in [Reproduction](docs/REPRODUCTION.md). Consult [Method](METHOD.md) for paper-to-code mapping and the visual-route caveat.

```bash
bash scripts/run_build.sh --help
bash scripts/run_rubric.sh --help
bash scripts/run_eval.sh --help
```

## Layout and artifacts

- `src/`, `experiments/`: memory builder, agents, loaders, mainline and component ablations.
- `configs/examples/`, `scripts/`, `tools/`, `tests/`: templates, stage entrypoints, analysis and model-free checks.
- `outputs/rubric/rubric_library.yaml`: fixed runtime rubric; generated memory and results are separate.
- `METHOD.md`, `docs/REPRODUCTION.md`, `docs/THIRD_PARTY_NOTICES.md`, `CAMERA_READY_CHECKLIST.md`: method map, reproduction guide, notices and preparation status.
- Manuscripts are maintained in Overleaf: `aaai.tex` is the 7-body/9-total-page proceedings version; `arxiv.tex` is the 15-page full version with the complete appendix embedded. Select the desired main document before downloading its PDF. In a downloaded source copy, delete the other entry TeX file before submission; keep shared figures, bibliography and styles. Paper PDFs and source ZIPs are not retained in this code repository. Neither version has been formally submitted by this tooling.

Regenerate the local code snapshot with `python tools/prepare_code_release.py`.
It writes `REVEAL_code.zip` and `CODE_MANIFEST.json` at the root and puts test
logs in git-ignored `.code_release_checks/`; paper ZIPs/PDFs are not included.

## Experiment coverage

Mainline and component ablations are present. New explicit entrypoints also cover
fixed-evidence-volume runs, caption/frame oracle evaluation, development-data
mapping, exact-only pool consolidation, parameter-grid planning and API usage/
wall-time reporting. These are tested new execution paths, not recovered historical
protocols or reproduced paper numbers. **Complete experiment coverage is still
partial**: the generic comparator, original semantic consolidation, oracle input
extraction and several baseline adapters/configurations remain unresolved.
See the [per-experiment inventory and commands](docs/REPRODUCTION.md).

## Citation

Provisional accepted-manuscript entry; update publication metadata when confirmed:

```bibtex
@unpublished{yan_reveal,
  title = {{REVEAL}: A Rubric-Guided Agent for Explicit Evidence Sufficiency Verification in Long-Video Question Answering},
  author = {Yan, Caijun and Zhou, Yang and Shi, Meixing and Sun, Haoran and Li, Yichen and Cai, Yuxiang and Jiang, Yankai},
  note = {Accepted at AAAI-27; final publication metadata pending}
}
```

## License

The experiment code and its associated documentation are distributed under the [MIT License](LICENSE), Copyright (c) 2026 Caijun Yan, as confirmed by the author. Retain the copyright and permission notice when redistributing copies or substantial portions of the software. Third-party code, dependencies, models, datasets and codecs retain their own licenses; see [third-party notices](docs/THIRD_PARTY_NOTICES.md). The code license does not relicense the separate paper PDFs, LaTeX archives, figures or publisher styles. GitHub upload will be handled by the author.
