# AI-powered 3D Reconstruction Viewer

Smart Technology assignment: an application that segments structures in DICOM volumes (2D **and** 3D),
measures their volume two independent ways, uses AI to improve and check the segmentation
(part a), and turns 1…N DICOM slices into a 3D model with generative AI (part b).
Developed and tested only on macOS (MacBook M2, 8 GB, macOS 14.7). The code and the setup instructions
below are written to also work on Windows and Linux (CPU or NVIDIA GPU), but this has **not been tested**,
and support on other operating systems is **not guaranteed**.
Everything runs locally; patient data never leaves the machine.

| Page | Demonstrates |
|---|---|
| Home | DICOM discovery, sorting by position, HU/intensity calibration, spacing warnings, safe metadata |
| 1 Segment & Measure | windowing, click-to-seed, 2D/3D region growing (4/8, 6/18/26 connectivity), morphology, voxel vs marching-cubes volume, 3D mesh, STL/OBJ export |
| 2 SAM2 Segmentation | SAM2-tiny point prompt + propagation through slices, Dice vs classical |
| 3 LLM Assistant | generative vision-LLM review as JSON, grounding, guardrails, "apply interval" (human-in-the-loop) |
| 4 Auto 3D Model | part b: LLM-planned reconstruction (many slices) or TripoSR image-to-3D (one slice), comparison with ground truth |

Theory and the link from every concept to its code: [THEORY.md](THEORY.md).

![pipeline figures](docs/figures/mra_threshold_leak.png)

### Screenshots

| | |
|---|---|
| ![home](docs/screenshots/01_home.jpg) Home: series chosen, geometry + warnings | ![seed](docs/screenshots/02_seed_and_parameters.jpg) Seed in the vertebral artery, suggested interval, 26-connectivity |
| ![volumes](docs/screenshots/03_volumes_and_3d.jpg) Two volume methods + rotatable 3D mesh | ![llm](docs/screenshots/04_llm_guardrails.jpg) Local LLM review next to the guardrail checks |

## Setup (Windows, macOS, Linux)

Requirements: Python 3.11, git, ~6 GB free disk (most of it PyTorch and model checkpoints).

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
SAM2_BUILD_CUDA=0 pip install --no-build-isolation "SAM-2 @ git+https://github.com/facebookresearch/sam2.git"
git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR.git third_party/TripoSR
python scripts/download_models.py        # SAM2-tiny (~160 MB) + TripoSR (~1.7 GB) into ./models
cp .env.example .env
streamlit run app/Home.py
```

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:SAM2_BUILD_CUDA="0"; pip install --no-build-isolation "SAM-2 @ git+https://github.com/facebookresearch/sam2.git"
git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR.git third_party/TripoSR
python scripts\download_models.py
copy .env.example .env
streamlit run app\Home.py
```

Then open http://localhost:8501, choose **Synthetic phantom** (works without any data) or
**DICOM series in ./data**, press *Load series*, and continue with the pages in the sidebar.

Notes:
* The device is chosen automatically: NVIDIA GPU (CUDA) → Apple GPU (MPS) → CPU. Everything works on CPU, only slower
  (SAM2 ~2 s per slice).
* On Linux, the default PyTorch wheel includes CUDA (~2.5 GB). For a CPU-only install, run
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` before `requirements.txt`.
* `python scripts/download_models.py --skip-triposr` skips the 1.7 GB TripoSR checkpoint; part b's single-slice mode
  then shows what is missing, everything else works.
* Without a local LLM (Ollama) or an Anthropic key the app still runs: the assistant page explains why it is
  disabled, and part b falls back to an Otsu threshold.
* macOS helper scripts used during development (everything kept inside the project folder, uv as package manager):
  `scripts/setup.sh`, `scripts/env.sh`, `scripts/start_ollama.sh`.

### DICOM data

The course DICOMs are patient data and are **not** in the repository. Unzip the course's `dicoms.zip` so the series
folders end up under `data/dicoms/` (e.g. `data/dicoms/20170223_MRA ARTERIEN HALS/...`). The synthetic phantom is
generated automatically into `data/phantom/` on first use.

### Local LLM (optional, Ollama)

Install Ollama from https://ollama.com (Windows, macOS, Linux), then:

```bash
ollama pull qwen2.5vl:3b        # ~3 GB vision-language model; images never leave the machine
```

The app talks to `http://127.0.0.1:11434` (`OLLAMA_HOST` in `.env`). If the Ollama registry is blocked on a
network, the same model can be built from Hugging Face GGUF files: see the two commands at the top of
[`scripts/ollama_import/Modelfile`](scripts/ollama_import/Modelfile).

### Cloud LLM (optional, Anthropic)

Set `LLM_BACKEND=anthropic` and paste your key after `ANTHROPIC_API_KEY=` in **this project's
`.env`** (never in your shell profile). The model is configurable (`ANTHROPIC_MODEL`,
default `claude-sonnet-5-5`). The app warns and asks for consent before pixel data is sent;
DICOM tags are never sent.

## Tests and generated material

```bash
pytest                              # 24 tests: volumes vs analytic phantom, sorting, spacing, HU, BFS = labelling, LLM schema/retry, part b, headless page smoke tests
python scripts/make_figures.py      # runs everything on phantom + real data → docs/figures, docs/results.json
python scripts/build_slides.py      # → docs/AI_3D_Reconstruction_Viewer.pptx
```

## Data used

* **Course DICOMs** (`dicoms.zip` → `data/dicoms`, git-ignored): MR only.
  * MRA neck, subtraction, 69 coronal slices, 0.5 mm pixels, 1.2 mm thick at 0.6 mm spacing
    (overlapping), one missing slice → used for the **vertebral + basilar arteries**.
  * MR head T2 (DUAL_TSE, TE 80 ms), 34 axial slices, 4 mm thick at 4.4 mm spacing → used for
    the **lateral ventricles**.
* **Synthetic CT phantom** (`recon3d/phantom.py`): sphere (33.51 ml) and ellipsoid (54.29 ml),
  0.8 × 0.8 × 2.5 mm voxels, partial volume simulated, filenames shuffled. Validates HU,
  sorting, spacing and both volume methods.

## Project layout

```
recon3d/            core library (no Streamlit)
  config.py         settings from .env, cache paths inside the project
  dicom_io.py       series discovery, geometric sorting, HU, spacing, safe metadata
  phantom.py        analytic phantom written as a DICOM series
  windowing.py      window/level, overlays
  segmentation.py   region growing (BFS + labelling), connectivity, morphology, seed interval
  volume.py         voxel and marching-cubes volumes, mesh export
  metrics.py        Dice, Jaccard, per-slice Dice
  sam2_seg.py       SAM2-tiny propagation with lazy frames
  llm/              backends (Ollama, Anthropic), schemas, prompts, guardrails
  reconstruct.py    part b strategies, Otsu baseline, mesh scaling
  triposr_runner.py TripoSR in a subprocess (stubs for torchmcubes/rembg)
  resources.py      device choice, memory release and measurement
  viz.py            Plotly meshes and charts
app/                Streamlit pages
scripts/            env, setup, model download, Ollama start, figures, slides
tests/              pytest
docs/               figures, results.json, screenshots
```

## Uninstall

Delete the project folder: the virtual environment, caches and model checkpoints all live inside it
(`.venv/`, `.cache/`, `models/`, `third_party/`). A model pulled with a system-wide Ollama is removed with
`ollama rm qwen2.5vl:3b`.

## Honesty notes

* SAM2 is a promptable *segmentation* foundation model - not generative. The generative
  components are the vision-LLM (text/JSON) and TripoSR (3D shapes).
* The local 3B LLM hallucinates numbers; every generated value is re-checked in code
  (guardrails) and the user decides. Nothing here is for clinical use.
