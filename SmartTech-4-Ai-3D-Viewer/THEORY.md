# THEORY - AI-powered 3D Reconstruction Viewer

This document explains the theory behind every step of the application and points to the
file/function where it is implemented. Numbers quoted here come from `docs/results.json`,
produced by `scripts/make_figures.py` on the synthetic phantom and the course MR data.

Contents
1. DICOM structure, geometry and intensity units
2. Voxel spacing and why it matters for volumes
3. Windowing (window/level)
4. Seeded region growing and connectivity
5. Morphological operations
6. Connected components
7. Marching cubes and surface meshes
8. Two volume methods and the partial-volume effect
9. Dice and other agreement metrics
10. SAM2: promptable segmentation with memory propagation
11. Vision-LLM assistance: structured output, grounding, guardrails, limits
12. Part b: automatic reconstruction and image-to-3D generative models
13. Resource constraints and how the design handles them
14. Results (generated)

---

## 1. DICOM structure, geometry and intensity units

A DICOM file is a list of *data elements* (tag, value representation, value), followed by
the pixel data. A CT/MR series is usually stored as one file per slice; files of the same
acquisition share a `SeriesInstanceUID`.

Three groups of tags define how a 2D slice sits in 3D patient space (DICOM's patient
coordinate system is LPS: +x = patient left, +y = posterior, +z = head):

| Tag | Meaning |
|---|---|
| `ImagePositionPatient` | x, y, z (mm) of the centre of the first pixel |
| `ImageOrientationPatient` | two unit vectors: direction of a row and of a column |
| `PixelSpacing` | distance between rows and between columns (mm) |

The slice normal is `n = row × col`. The position of slice *k* along the stack is the scalar
projection `d_k = n · ImagePositionPatient_k`. **Sorting by `d_k` is the only robust order**:
filenames and `InstanceNumber` are not guaranteed to follow anatomy. The phantom writer
deliberately shuffles filenames *and* instance numbers to prove the loader does not rely on them.

* Implemented in `recon3d/dicom_io.py`: `slice_normal`, `sort_slices`, `load_series`.
* Mixed matrix sizes in a series (e.g. a localiser) are filtered out; exact duplicate
  positions are removed.
* Pixel data may be compressed (the course data is JPEG-lossless); `pylibjpeg` decodes it.

**Hounsfield units (CT).** Stored pixel values are integers; the physical value is
`value = raw × RescaleSlope + RescaleIntercept`. For CT this gives HU, a linear scale of
X-ray attenuation relative to water: `HU = 1000 × (μ − μ_water) / μ_water`, so water = 0,
air ≈ −1000, fat ≈ −100, soft tissue 20–80, bone 300–2000. The phantom stores
`HU + 1024` as unsigned integers with intercept −1024, like many scanners
(`recon3d/phantom.py::write_phantom_series`, `dicom_io.py::to_physical`).

**MR has no absolute unit.** The signal depends on sequence, coil, gain and scaling, so
the same tissue can have different values between scanners and even between series. The
app labels MR values "a.u." (arbitrary units). Consequence: thresholds learned on one MR
series do not transfer, which is one motivation for AI assistance.

**Privacy.** Only a whitelist of geometry/technique tags is read out
(`dicom_io.py::SAFE_TAGS`, `safe_metadata`). Names, IDs, birth dates, study dates,
institution and UIDs are never shown, and study dates are stripped even from folder names.
Only pixel data and spacing are ever passed to AI components.

## 2. Voxel spacing

A voxel is a box of size `dz × dy × dx` mm. In-plane spacing comes from `PixelSpacing`;
the slice spacing comes from the *positions* (`dicom_io.py::compute_slice_spacing`,
median of the gaps, robust to one missing slice).

`SliceThickness` is the thickness of the reconstructed slab and is **not** the same thing:

* MRA (course data): thickness 1.2 mm, spacing 0.6 mm → *overlapping* reconstruction;
  additionally one gap of 1.2 mm → one slice missing. The app warns about both.
* T2 head: thickness 4.0 mm, spacing 4.4 mm → *gapped* (0.4 mm not imaged).

For volumes, each slice represents the space up to the next slice centre, so the
position-derived spacing is the correct `dz`. Using `SliceThickness` would make the MRA
volumes twice as large and the T2 volumes 9 % too small.

Anisotropic voxels (here up to 0.72 × 0.72 × 4.4 mm) affect everything downstream:
structuring elements are sized in mm (`segmentation.py::radius_mm_to_vox`), reformatted
views are stretched by `dz/dx` (`app/ui_common.py::plane_aspect`), marching cubes receives
the spacing, and the seed-statistics neighbourhood is defined in mm (a "2-voxel" radius
would reach 8.8 mm into other slices).

**Analysis grid.** 640 × 640 in-plane is down-sampled ×2 by *block averaging*
(`dicom_io.py::resample_inplane`): it mimics a coarser detector (physically meaningful
partial-volume behaviour), unlike striding which would alias thin vessels away. Spacing is
scaled accordingly, so volumes stay in physical units, at 4× less memory and compute.

## 3. Windowing

A display shows ~256 grey levels; CT spans ~4000 HU. Window/level maps
`[L − W/2, L + W/2]` linearly to black…white and clips outside
(`recon3d/windowing.py::apply_window`). Narrow windows separate similar soft tissues
(brain W 80), wide windows show bone and air. Presets: soft tissue (40/400), bone
(400/1800), lung (−600/1500), brain (40/80). MR has no fixed presets, so the app uses a
percentile window (1st–99.5th percentile, `auto_window`).

Windowing is **display only**: region growing and volumes always use the raw calibrated
values. SAM2 and the LLM, however, *see images*, so for them the window is part of the input
(the SAM2 page lets you choose it).

## 4. Seeded region growing and connectivity

Region growing starts from a seed voxel and repeatedly adds neighbours that satisfy a
homogeneity predicate. With a fixed interval predicate `lo ≤ I(v) ≤ hi` the result equals
"threshold the image, keep the connected component that contains the seed".

* `segmentation.py::region_grow_bfs_2d` - textbook breadth-first version with an explicit
  queue (the frontier). Each pixel is visited once → O(N).
* `segmentation.py::region_grow` - threshold + `scipy.ndimage.label`, ~100× faster in C.
  `tests/test_core.py::test_bfs_equals_label_based_growing` proves both give identical masks.

**Connectivity** defines the neighbourhood:

| | 2D | 3D |
|---|---|---|
| faces only | 4 | 6 |
| + edges | 8 | 18 |
| + corners | - | 26 |

Higher connectivity follows thin oblique structures (a vessel running diagonally through
voxels touches its neighbours only at edges or corners) but also leaks through one-voxel
diagonal bridges. On the MRA at threshold 2500, 6-connectivity gives 0.41 ml and
26-connectivity 0.87 ml for the same seed - the vertebral artery breaks into pieces with 6.
On the T2 ventricles at threshold 450, 26-connectivity leaks into the entire subarachnoid
CSF (391 ml).

**2D vs 3D.** 2D mode grows only inside the displayed plane (native or reformatted) and
reports an area; 3D mode grows through the volume and reports a volume. An optional slice
range limits 3D growth (a simple, effective leak stopper along the slice axis).

**Choosing the interval.** When the user clicks, a classical *confidence-connected* interval
is proposed (`segmentation.py::suggest_range`): start with mean ± 2.5 SD in a 2 mm
neighbourhood, grow, recompute mean and SD from the whole grown region, repeat 3 times
(the idea of ITK's ConfidenceConnectedImageFilter). It always includes the seed value.
Too many iterations drift (statistics creep outward) - 3 is a compromise. A stop rule keeps the previous interval when the region "explodes" (>10× growth or >2 % of the volume): on thin vessels the first neighbourhood already contains background, and the statistics would otherwise describe the background. The suggestion stays seed-sensitive: one voxel apart on the MRA gives [1831, 3395] (leak, 79 ml) or [2491, 3785] (0.9 ml).

## 5. Morphological operations

Binary morphology probes a mask with a structuring element *B* (here an ellipsoid sized in mm):

* erosion `A ⊖ B`: keep voxels where *B* fits entirely inside A (shrinks, removes thin parts)
* dilation `A ⊕ B`: add voxels where *B* touches A (grows, bridges gaps)
* opening = erosion then dilation: removes structures thinner than *B*, keeps the rest's shape
* closing = dilation then erosion: fills gaps and concavities smaller than *B*
* hole filling: fill background regions not connected to the border

`segmentation.py::morphological_cleanup` applies **opening → keep the seed component →
closing → hole filling**. The order matters: a leak usually connects through a thin bridge;
opening cuts the bridge, the leak becomes a separate component, and keeping only the seed's
component drops it. Hole filling runs in 3D and slice-by-slice (3D filling only fills
fully enclosed cavities). Caveat (MRA figure): on 2–3-voxel-wide vessels opening erodes the
vessel itself, so morphology is not a universal fix.

## 6. Connected components

Connected-component labelling assigns one label per maximal set of mutually connected
foreground voxels (two-pass union-find or BFS; scipy uses an efficient C implementation).
Used for: region growing (seed component), leak removal after opening
(`segmentation.py::keep_component`, with a nearest-component fallback via a distance
transform when the seed itself was eroded), and part b's automatic reconstruction
(`reconstruct.py::apply_plan`: keep the largest component or all above a minimum volume).

## 7. Marching cubes

Marching cubes (Lorensen & Cline, 1987) extracts an iso-surface `f(x) = c` from a 3D grid:
for each cube of 8 neighbouring voxels, the inside/outside pattern of its corners
(2⁸ = 256 cases, reduced by symmetry) selects a triangle configuration; vertices are placed
on cube edges by linear interpolation of `f`. The result is a triangle mesh.

`volume.py::mask_to_mesh` runs `skimage.measure.marching_cubes` on the mask at level 0.5
with the voxel spacing, after cropping to the bounding box (cost ∝ grid size) and
zero-padding (so the surface is closed even where the object touches the border). Optional
Gaussian smoothing of the 0/1 field gives a smoother, less "Lego-like" surface for display
and 3D printing; `step_size > 1` produces lighter meshes for interactive display
(`viz.py::display_mesh`). Meshes are rotated into patient axes with the
`ImageOrientationPatient` matrix so the head is up (`viz.py::to_patient`; a rotation, so
volume is unchanged). Export: STL/OBJ via trimesh (`volume.py::mesh_bytes`).

## 8. Two volume methods and the partial-volume effect

**(i) Voxel counting:** `V = N × dz·dy·dx` mm³, ÷1000 → ml (`volume.py::voxel_volume_ml`).

**(ii) Mesh volume via the divergence theorem:** for a closed surface S enclosing V,
`∭ ∇·F dV = ∯ F·n dA`. Choosing `F = x/3` (∇·F = 1) gives `V = ⅓ ∯ x·n dA`. For a triangle
mesh this becomes a sum of signed tetrahedra formed by the origin and each triangle:
`V = Σ v₀·(v₁ × v₂) / 6`. trimesh implements exactly this (`mesh.volume`); it needs a
watertight, consistently oriented mesh (checked and reported in the app).

**Partial-volume effect.** A boundary voxel contains part object, part background; its
value is roughly the volume-weighted average. A threshold then makes an all-or-nothing
decision. If the threshold lies midway between object and background, over- and
under-counted boundary voxels cancel on average → unbiased volume. A narrow interval around
the object's core value drops the whole boundary shell → systematic under-estimation.
The phantom simulates partial volume by supersampling each voxel 3×3×3
(`phantom.py::_coverage`), so this is testable:

* midpoint threshold: both methods within ~1–3 % of the analytic volume (sphere 33.51 ml,
  ellipsoid 54.29 ml) - `tests/test_core.py::test_volumes_match_analytic`;
* narrow interval (sphere, ≥ 376 HU): ≈ −9 %.

Marching cubes on a *binary* mask at level 0.5 cuts the voxel corners and is usually
slightly smaller than voxel counting. The relative difference grows with the
surface-to-volume ratio: small for compact organs, larger for thin vessels.

## 9. Dice and other agreement metrics

`Dice = 2|A∩B| / (|A|+|B|)`, `Jaccard (IoU) = |A∩B| / |A∪B|`, related by `D = 2J/(1+J)`
(`recon3d/metrics.py`). Dice weights overlap twice, so it is more forgiving than IoU.
Neither says *where* masks differ, so the app also shows per-slice Dice and the volume
difference: two masks can have Dice 0.9 but differ 15 % in volume if one is systematically
fatter at the boundary. **On patient data neither mask is ground truth** - Dice then
measures agreement between methods, not correctness. Only the phantom gives correctness.

## 10. SAM2 - promptable segmentation with memory propagation

SAM2 (Segment Anything 2, Meta 2024) consists of
* a hierarchical ViT image encoder (Hiera; we use the *tiny* variant, 39 M parameters),
* a prompt encoder for points/boxes/masks,
* a lightweight mask decoder that combines image features and prompt embeddings, and
* for video, a **memory bank** of past frames' features and predicted masks, read through
  **memory attention**, so the object is tracked from frame to frame.

It was trained on ~1 B masks (SA-1B) plus a large video dataset (SA-V) to segment *whatever
the prompt points at* - it has no notion of anatomy. It is a **foundation model** that
generalises zero-shot, but it is **discriminative, not generative**: it outputs masks, not
new content.

Implementation (`recon3d/sam2_seg.py::sam2_propagate`): the windowed volume becomes an
8-bit "video" (slice = frame); the user's seed is a positive point prompt on the seed slice
(optionally plus a box from the classical mask, `box_from_mask`); `propagate_in_video` runs
forward and then backward from the seed slice. The per-slice mask logits > 0 form the 3D mask.
The app compares it with the classical mask (Dice 3D, Dice on the seed slice, per-slice Dice,
volumes).

Observed behaviour: excellent on compact blobs (phantom Dice ≈ 0.97–0.98), weak on thin,
oblique vessels in coronal slices (Dice ≈ 0.4 in 3D): from slice to slice a vessel's
cross-section moves and changes shape, which looks like a different object to a model
trained on natural videos.

## 11. Vision-LLM assistance - the generative component of part a

A vision-language model (here Qwen2.5-VL-3B locally via Ollama, or Claude via the
Anthropic API) receives (`recon3d/llm/assistant.py::review_segmentation`):
* image 1: a montage of key slices with the mask contour (slice numbers burnt in),
* image 2: a maximum-intensity projection with the mask outline,
* text: modality, spacing, current interval, both volumes, intensity percentiles inside the
  mask and in a 2-voxel shell outside it, the area-per-slice profile, **automatic checks
  computed by code** (area jumps, extent in mm, mask spanning the field of view, weak
  boundary), the seed value, and a **reference table of normal volumes**.

**Structured output.** The answer must follow a JSON schema derived from a pydantic model
(`llm/schemas.py::SegmentationAssessment`, `strict_json_schema`). Ollama enforces it with
grammar-constrained decoding (the sampler can only emit tokens that keep the JSON valid);
Anthropic enforces it with structured outputs (`output_config.format`). The reply is
validated again by pydantic (shape + semantic rules such as lower < upper) and by a
context rule (the interval must contain the seed value). On failure the error is fed back
for **one retry** (`assistant.py::call_validated`).

**Grounding (retrieval-augmented prompting).** Small models misremember facts. Supplying
measured statistics and a reference table turns "recall" into "compare".

**Guardrails.** In testing, the 3B model still produced valid JSON with invalid reasoning:
on a 391 ml leak it answered quality "good", "typical 7–30 ml", volume "plausible", and an
interval that excluded the seed value. `assistant.py::audit_assessment` re-checks every
generated number in code: measured volume vs the model's own range and vs the reference
table, quality vs automatic leak flags, interval vs seed. Contradictions are shown next to
the model's answer; an unusable interval is replaced by the classical confidence-connected
interval (and labelled as such). The user decides whether to apply it (human-in-the-loop).

**Limits.** Hallucination (fluent, confident, wrong), no ground truth, cannot read exact
pixel values from an image, sensitive to rendering and prompt, non-deterministic across
versions. Key-order tricks ("observations first") do not work with Ollama, which emits
schema keys alphabetically. **Local vs cloud:** local keeps images on the machine (privacy,
no cost) but a 3B model reasons poorly and needs ~1 min on 8 GB RAM; a cloud model reasons
much better but sends pixel data to a third party (the app shows a warning and requires
explicit consent; no DICOM tags are ever sent). The Anthropic backend is implemented
(`llm/backends.py::AnthropicBackend`) but was not run because no API key was configured.

## 12. Part b - automatic reconstruction and image-to-3D

How much 3D information exists decides what is possible (`reconstruct.py::choose_strategy`):

**N ≥ 8 slices - the LLM plans, code measures.** The vision-LLM receives a slice montage, a
MIP and the histogram and returns a `ReconstructionPlan` (target, interval, component
filtering, smoothing) - `llm/assistant.py::plan_reconstruction`. Deterministic code then
thresholds, labels components and runs marching cubes (`reconstruct.py::apply_plan`). An
**Otsu** threshold (maximises between-class variance of the histogram) is the classical
baseline and the fallback when no LLM is available (`reconstruct.py::otsu_plan`). Here
generative AI automates choices; the geometry stays measured.

**N < 8 slices - image-to-3D generation (TripoSR).** The object is segmented on one slice,
cropped, given a transparent background and centred like TripoSR's training renders
(`triposr_runner.py::prepare_rgba`, `composite_on_grey`). TripoSR (VAST/Stability AI, 2024):
a DINO ViT encodes the image into tokens; a transformer *generates* a triplane
representation (three orthogonal 2D feature planes); an MLP decodes any 3D point's
features into density; marching cubes on a density grid (resolution 128) gives the mesh.
The mesh is unit-less, so it is scaled so that its largest extent matches the object's
in-plane extent in mm (`reconstruct.py::scale_generated_mesh`) - the only real size
information in a single slice.

**Why single-slice 3D is ill-posed.** Reconstructing a 3D shape from one cross-section is an
inverse problem without a unique solution: infinitely many shapes share that cross-section
(a disk could be a sphere, a cylinder, a lens…). A generative model resolves the ambiguity
with its learned **prior** - here everyday objects from Objaverse, not anatomy - so the
missing depth is *hallucinated*: plausible-looking, but not measured. The comparison view
puts the generated mesh next to the region-grown ground truth from all slices and reports
the volume error. Not diagnostically valid.

## 13. Resource constraints (8 GB RAM, limited disk)

* **One heavy model at a time**, loaded on button press and released afterwards
  (`del`, `gc.collect()`, `torch.mps.empty_cache()`; `recon3d/resources.py::release`).
  Ollama: `keep_alive=0` unloads the model after each answer, `OLLAMA_MAX_LOADED_MODELS=1`.
  No `st.cache_resource` for models; `st.cache_data` only for light header scans.
* **Smallest variants:** SAM2 hiera-tiny, Qwen2.5-VL 3B (Q4_K_M), TripoSR at
  marching-cubes resolution 128 with chunked density queries.
* **Memory-lean data:** int16 volumes (a float64 copy would be 4× larger), in-plane block
  averaging, uint8 windowed frames; SAM2 frames are produced lazily (one at a time) instead of
  the stock loader's 3×1024×1024 float32 per frame (~870 MB → ~7 MB for 69 slices).
* **Process isolation for TripoSR** (`triposr_runner.py::run_triposr`): a child process
  returns *all* memory to the OS when it exits (Python/PyTorch allocators often keep freed
  memory) and a hard crash cannot take the app down. torchmcubes (needs compiling) and
  rembg (+180 MB) are replaced by small stub modules.
* **Apple GPU (MPS):** used where it works. With PyTorch 2.15 on macOS 14, SAM2 hits a Metal
  API that only exists on newer macOS and the process aborts with an Objective-C exception
  that Python cannot catch - so the device is chosen *before* running
  (`resources.py::pick_device(mps_needs_macos=15)`), and SAM2/TripoSR run on CPU here.
* **Disk:** every cache and model lives inside the project (`scripts/env.sh`,
  `recon3d/config.py`), so deleting the folder removes everything.

---

## 14. Results (generated by `scripts/make_figures.py`)

### Phantom - volume validation (analytic ground truth)

| object | true ml | interval | voxel ml (err) | mesh ml (err) |
|---|---|---|---|---|
| sphere | 33.51 | midpoint threshold (≥ 200 HU) | 33.62 (+0.3 %) | 33.56 (+0.1 %) |
| sphere | 33.51 | narrow seed range (≥ 376 HU) | 30.49 (-9.0 %) | 30.43 (-9.2 %) |
| ellipsoid | 54.29 | midpoint threshold (≥ 40 HU) | 54.24 (-0.1 %) | 54.15 (-0.3 %) |
| ellipsoid | 54.29 | narrow seed range (≥ 56 HU) | 52.41 (-3.5 %) | 52.33 (-3.6 %) |

![phantom](docs/figures/phantom_segmentation.png)

### Real data - classical segmentation

* **MRA, vertebral + basilar arteries** (seed in the vertebral artery, [2000, max], 26-connectivity): **2.91 ml** voxel / 2.74 ml mesh (-5.8 %), computed in 0.36 s. Threshold 1800 leaks to 85 ml; opening 1 mm leaves 4.7 ml (also erodes the vessel).
* Threshold/connectivity sweep (voxel ml): 1800/6-conn → 83.80; 1800/26-conn → 85.34; 2000/6-conn → 2.83; 2000/26-conn → 2.91; 2200/6-conn → 1.41; 2200/26-conn → 1.42; 2500/6-conn → 0.41; 2500/26-conn → 0.87.
* **T2, lateral ventricles** ([550, max], 6-connectivity): **19.2 ml** voxel / 18.7 ml mesh (adult reference ≈ 7–30 ml). [450, max] with 26-connectivity leaks to 391 ml; with a 1 mm opening 72 ml.

![leak](docs/figures/mra_threshold_leak.png)

### SAM2-tiny vs classical (CPU)

| case | Dice 3D | Dice seed slice | SAM2 ml | classical ml | time | peak RSS |
|---|---|---|---|---|---|---|
| phantom_sphere | 0.970 | – | 35.66 | 33.62 | 93 s / 48 slices | 1782 MB |
| phantom_ellipsoid | 0.983 | – | 55.80 | 54.24 | 91 s / 48 slices | 1782 MB |
| mra | 0.356 | 0.65 | 2.58 | 2.29 | 59 s / 31 slices | 1782 MB |
| ventricles | 0.379 | 0.73 | 67.56 | 15.88 | 31 s / 17 slices | 1782 MB |

On the phantom SAM2 over-segments slightly (+6 % / +3 % vs analytic) - its masks include the partial-volume rim. On real data it agrees well on the prompted slice (Dice 0.65–0.73) but propagation drifts: on 4.4 mm T2 slices it spreads to non-ventricular CSF (4× the classical volume), on the coronal MRA it loses the thin vessel.

![sam2](docs/figures/sam2_comparison.png)

### Vision-LLM assistant (local qwen2.5vl:3b, Q4_K_M)

Input: the deliberately leaking ventricle segmentation (391 ml). Time 69 s (3735 input / 319 output tokens), retry used: True.

* First prompt (no grounding): quality "good", typical **350.0–500.0 ml** for lateral ventricles (true ≈ 7–30 ml), volume "plausible" → hallucinated anatomical prior.
* Grounded prompt (statistics, automatic checks, reference table): typical range now correct (7.0–30.0 ml), but still quality "good", plausibility "plausible" and interval [400, 450] that excludes the seed (also after the retry) → wrong reasoning on correct facts.
* Guardrails flagged: LLM says 'plausible', but 391.4 ml vs its own range 7-30 ml is 'too_large'. / LLM rates quality 'good' although the automatic checks report a likely leak. / Suggested interval [400, 450] excludes the seed value 668; offering the classical seed-statistics interval instead.
* Effective plausibility after guardrails: **too_large**; offered interval [556, 672] (classical seed statistics (LLM suggestion rejected)) → re-segmentation **32.3 ml** (26-connectivity; 6-connectivity gives the 19.2 ml above).
* Anthropic backend: implemented, not run (no API key configured), so a local-vs-cloud comparison on the same case could not be made.

![llm input](docs/figures/llm_input_ollama.png)

### Part b

* **Many slices (MRA, 69):** LLM plan target "vessels", interval [1217, 1450] (≈ background median) → guardrail: plan selects 45 % of all voxels - that is background, not a structure → rejected (1847 ml). Otsu fallback (threshold 1626): arterial tree + aortic arch, **113 ml** (mesh 110 ml). Plan took 27 s.
* **One slice → TripoSR, phantom ellipsoid:** generated 21.1 ml vs 54.2 ml from all slices (-61 %); 11 s on cpu, child peak RSS 3398 MB, 19482 faces.
* **One slice → TripoSR, ventricles (input: one lateral ventricle on one slice):** generated 0.7 ml vs 19.2 ml from all slices (-97 %); 12 s on cpu, child peak RSS 3416 MB, 6892 faces.

TripoSR treats the input as a *photograph of an object* and generates a flat, plate-like body (the image looks like a frontal view of a flat object), whereas a DICOM slice is a *cross-section* - a domain gap on top of the ill-posedness.

![part b](docs/figures/partb_triposr_vs_truth.png)

### Resources

* Peak RSS during the SAM2 runs (figure script process): 1782 MB; TripoSR child process: 3416 MB; local LLM runs in the Ollama server (~3 GB while loaded, unloaded after each answer).
