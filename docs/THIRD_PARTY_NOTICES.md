# Third-party notices and dependency inventory

REVEAL experiment code is covered by the root [MIT License](../LICENSE),
Copyright (c) 2026 Caijun Yan. The third-party copyright notices and license
information below remain applicable to their respective components; the root
license does not replace them.

**Informational inventory only — not a license and not legal advice.** Generated
2026-12-09 (UTC) from the preparation environment and carried forward on
2026-12-10 after source-only packaging review. This is not a claim of a new
upstream-license audit or a validated inference environment. License names below are the values
reported by the installed distribution metadata (`*.dist-info/METADATA`), the
PyPI project JSON, or a license file inside the published wheel. They were not
independently re-validated against every upstream repository because GitHub and
Hugging Face were unreachable from the preparation host. The raw retrieval log
from that review is not part of this repository.

No third-party dependency wheel, model weight or dataset is intentionally
bundled in the REVEAL source preparation package. This inventory is not an independent code-originality certification. Users install dependencies themselves. If a
future distribution (container image, wheelhouse, VM image) *does* bundle them,
the distributor must satisfy the corresponding license obligations, including
shipping license texts/notices and, for LGPL components, the relinking/source
requirements.

## 1. Base / model-free group in `requirements.txt`

| Package | Observed license | Notes |
|---|---|---|
| numpy | BSD-3-Clause | |
| pandas | BSD-3-Clause | |
| pyarrow | Apache-2.0 | Implicit engine for `pandas.read_parquet`. |
| pillow | HPND | Historical Permission Notice and Disclaimer (permissive). |
| pyyaml | MIT | |
| pydantic | MIT | |
| requests | Apache-2.0 | |
| aiohttp | Apache-2.0 | |
| opencv-python (`cv2`) | Apache-2.0 (package metadata) | The wheel **bundles FFmpeg and Qt5 shared libraries**; see §4. |
| pydantic-core | MIT | Transitive via pydantic. |

These are all permissive and can be used by an MIT-licensed project without
changing the license of REVEAL's own source. Their notices must still be retained
in binary distributions.

## 2. Model / serving group in `requirements.txt`

| Package | Observed license | Notes |
|---|---|---|
| torch | BSD-3-Clause | Wheels may include NVIDIA CUDA/cuDNN components under NVIDIA terms, which BSD-3-Clause does not cover. |
| torchvision | BSD-3-Clause | |
| transformers | Apache-2.0 | |
| accelerate | Apache-2.0 | |
| qwen-vl-utils | Apache-2.0 | PyPI 0.0.14 metadata; not installed here. |
| huggingface_hub | Apache-2.0 | |
| safetensors | Apache-2.0 | |
| sentencepiece | Apache-2.0 | |
| protobuf | BSD-3-Clause | |
| einops | MIT | |
| av (PyAV) | BSD-3-Clause wrapper | The observed wheel bundles a **GPL-enabled FFmpeg** build; see §4. |
| decord | Apache-2.0 | Optional extra of `qwen-vl-utils[decord]`; not installed here. |
| vllm | Apache-2.0 | Optional; install separately in a compatible serving environment. |
| FlagEmbedding | MIT | Optional local BGE backend; license read from the PyPI 1.4.2 wheel (`Copyright (c) 2022 staoxiao`). |
| sentence-transformers | Apache-2.0 | Optional local SigLIP backend. |

`decord2` (Apache-2.0) was present on the preparation host but is **not** a
declared dependency of this project; do not present it as required.

## 3. Test / development dependencies

The unified `requirements.txt` includes a test group; FastAPI also supports the optional embedding service, for which uvicorn is an additional optional dependency:

| Package | Observed license | Purpose |
|---|---|---|
| fastapi | MIT | FastAPI app / `TestClient` for optional fake-encoder route tests. Observed 0.128.0. |
| httpx | BSD-3-Clause | Required by `fastapi.testclient.TestClient`. Observed 0.28.1 (PyPI latest 0.29.0 at review time). |

Notable transitive packages: starlette (BSD-3-Clause), anyio (MIT),
httpcore (BSD-3-Clause), h11 (MIT), certifi (MPL-2.0), urllib3 (MIT),
idna (BSD-3-Clause), charset-normalizer (MIT), uvicorn (BSD-3-Clause).
The dependency inventory is not a validated GPU lockfile; a future version could change license terms, so re-check before freezing a distribution. MPL-2.0 is file-level copyleft: using unmodified certifi as a dependency is fine;
if its files are modified and distributed, the MPL terms for those files apply.

## 4. FFmpeg, PyAV, OpenCV, and codec obligations (important)

The code calls the **external** `ffmpeg` and `ffprobe` executables through
`subprocess` (`src/build_memory/core/frame_pipeline.py`,
`experiments/core/reveal.py`, `experiments/reveal_27b.py`). It also imports
`cv2` and, for the serving stack, `av`.

Evidence collected on the preparation host:

- System `ffmpeg 6.1.1-3ubuntu5` was configured with `--enable-gpl` and links
  GPL codecs such as x264/x265. Invoking a separate GPL program as a subprocess
  is not the same as linking it into REVEAL, but **redistributing that binary**
  (for example inside a container) triggers GPL obligations.
- The installed PyAV 17.0.1 wheel (`av`) declares BSD-3-Clause for the Python
  wrapper, but its `av.libs/` directory contains FFmpeg 8.0.1 shared libraries
  together with `libx264` and `libx265`. The embedded FFmpeg configuration
  includes `--enable-version3 --enable-libx264 --enable-libx265`, i.e. a
  **GPL-enabled** FFmpeg build. The wheel does not ship the FFmpeg COPYING files
  in its `dist-info/licenses/` directory.
- The installed `opencv-python` wheel declares Apache-2.0 for the package and
  states in `LICENSE-3RD-PARTY.txt` that "FFmpeg is redistributed within all
  opencv-python packages". Its `opencv_python.libs/` contains FFmpeg 5.x shared
  libraries and Qt5 libraries, but no `libx264`/`libx265`; this looks like an
  LGPL FFmpeg build, but the exact build configuration was not shipped and
  should be confirmed before redistributing the wheel.

Practical consequences:

1. **Do not vendor `av`, `av.libs`, `opencv-python`, Qt5, or FFmpeg binaries in
   the MIT source repository.** Installing them at the user's site keeps the
   distribution boundary at "dependency", not "bundled code".
2. If a container or binary bundle is ever published, treat the bundled FFmpeg
   build as GPL (PyAV wheel) or verify it as LGPL (OpenCV wheel), include the
   corresponding license texts, and provide source/relink information where
   required. The GPL-enabled PyAV wheel cannot simply be relicensed under MIT.
3. H.264/H.265 and other codecs may carry patent/licensing obligations separate
   from copyright licenses. This review does not evaluate patent licensing.
4. Prefer documenting "install ffmpeg/ffprobe from your distribution" over
   shipping a codec build.

## 5. Models (not covered by any REVEAL software license)

| Asset | Observed license | Evidence |
|---|---|---|
| BAAI/bge-m3 | MIT | Local model card front matter (`license: mit`); HF cache revision `5617a9f61b028005a4858fdac845db406aefb181`. |
| google/siglip-large-patch16-384 | Apache-2.0 | Local model card front matter (`license: apache-2.0`); HF cache revision `ce005573a40965dfd21fd937fbdeeebf2439fc35`. |
| Qwen/Qwen3.5-27B | **UNRESOLVED** | Local checkpoint has `config.json` but no README, LICENSE, or license field. The official model card must be checked before any redistribution or public claim. |

Model weights are not included and are not relicensed by MIT. Users must obtain
them from the official distributor and comply with the model license and
acceptable-use terms.

## 6. Datasets (not included, not relicensed)

Video-MME, LVBench, LongVideoBench, EgoLifeQA, and Ego-R1-Bench are not
redistributed. No dataset copy was present at the configured paths during this
review, and Hugging Face was unreachable, so their exact licenses/terms were
**not verified here**. Obtain each dataset from its official distributor and
check research-use, non-commercial, source-platform, consent, and
ethics/IRB conditions. An MIT license on REVEAL code grants no rights to videos,
annotations, subtitles, frames, or derived captions.

## 7. How to keep this notice accurate

- Re-run the metadata collection after changing `requirements.txt`; do not
  assume a future version keeps the same license.
- Keep this dependency inventory with the source distribution.
- If any third-party source code is later copied into the repository, add its
  copyright line and license text here and in a `LICENSES/` directory.
- This document is not a substitute for the actual license texts. Obtain them
  from each upstream project when preparing a binary/container distribution.
