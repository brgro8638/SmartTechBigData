"""Home page: choose and load a dataset, show non-identifying metadata."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from ui_common import page_setup

from recon3d.config import DATA_DIR, SETTINGS
from recon3d.dicom_io import list_series, load_series, resample_inplane
from recon3d.phantom import PhantomSpec, ensure_phantom

page_setup("AI 3D Reconstruction Viewer")

st.title("AI-powered 3D Reconstruction Viewer")
st.markdown(
    """
**Part a)** segment a structure in 2D *and* 3D from a click, measure its volume two ways,
and use AI to improve / check the segmentation. **Part b)** turn 1..N DICOM slices into a 3D model
with generative AI.

| Page | What it demonstrates |
|---|---|
| **1 Segment & Measure** | DICOM geometry, windowing, seeded region growing (2D/3D, 6/18/26-connectivity), morphology, voxel-count vs marching-cubes volume |
| **2 SAM2 Segmentation** | promptable foundation model (SAM2-tiny) propagated through slices, Dice vs classical |
| **3 LLM Assistant** | *generative* vision-LLM reviews the mask, suggests a new intensity range (human-in-the-loop) |
| **4 Auto 3D Model** | part b: LLM-planned automatic reconstruction (many slices) or TripoSR image-to-3D (1 slice) |
"""
)

st.info(
    "Honesty note: SAM2 is a *promptable segmentation* foundation model (discriminative, not generative). "
    "The generative components are the vision-LLM (text/JSON generation) and TripoSR (3D shape generation)."
)


@st.cache_data(show_spinner=False)
def _scan(root: str) -> list[tuple[str, str, int, list[str]]]:
    """Header-only scan, cached because it is light (strings only)."""
    return [(s.label, s.modality, s.n_files, [str(f) for f in s.files]) for s in list_series(Path(root))]


st.header("1 · Choose data")
source = st.radio(
    "Source",
    ["Synthetic phantom (CT, known volumes)", "DICOM series in ./data", "Another folder"],
    horizontal=True,
)

series = []
if source.startswith("Synthetic"):
    spec = PhantomSpec()
    st.caption(
        f"Sphere r = {spec.sphere_radius_mm:.0f} mm → **{spec.sphere_volume_ml:.2f} ml** (400 HU); "
        f"ellipsoid {spec.ellipsoid_semi_axes_mm[2]:.0f}×{spec.ellipsoid_semi_axes_mm[1]:.0f}×"
        f"{spec.ellipsoid_semi_axes_mm[0]:.0f} mm semi-axes → **{spec.ellipsoid_volume_ml:.2f} ml** (80 HU); "
        f"spacing {spec.spacing[1]}×{spec.spacing[2]}×{spec.spacing[0]} mm (anisotropic), filenames shuffled."
    )
    series = _scan(str(ensure_phantom()))
else:
    root = str(DATA_DIR) if source.startswith("DICOM") else st.text_input("Folder with DICOM files", value=str(DATA_DIR))
    if root and Path(root).exists():
        series = _scan(root)
    if not series:
        st.warning("No DICOM series found there.")

if series:
    labels = [f"{lab}  ({mod}, {n} files)" for lab, mod, n, _ in series]
    default = next((i for i, lab in enumerate(labels) if "subtraktion" in lab), 0)
    pick = st.selectbox("Series", range(len(series)), index=default, format_func=lambda i: labels[i])
    label, modality, n_files, files = series[pick]
    factor = st.select_slider(
        "Analysis grid (in-plane downsampling)",
        options=[1, 2, 4],
        value=2 if source != "Synthetic phantom (CT, known volumes)" else 1,
        help="Block-averaging 640×640 to 320×320 cuts memory and compute 4× and keeps volumes in "
        "physical units (spacing is scaled). Use 1 for the most accurate partial-volume behaviour.",
    )
    if st.button("Load series", type="primary"):
        with st.spinner("Reading, sorting by ImagePositionPatient, converting to physical units…"):
            vol = load_series([Path(f) for f in files], label)
            vol = resample_inplane(vol, factor)
        st.session_state.update(vol=vol, seed=None, seg=None, sam2=None, llm=None)
        for k in ("seg_range_slider", "seg_range_saved", "seg_range_pending"):
            st.session_state.pop(k, None)
        st.rerun()

vol = st.session_state.get("vol")
if vol is not None:
    st.header("2 · Loaded volume")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**Geometry**")
        st.write(
            {
                "array shape (z, y, x)": vol.shape,
                "voxel spacing (dz, dy, dx) mm": tuple(round(s, 3) for s in vol.spacing),
                "voxel volume (mm³)": round(vol.voxel_volume_mm3, 4),
                "units": vol.units + (" (Hounsfield)" if vol.is_ct else " (MR has no absolute scale)"),
                "value range": (int(vol.data.min()), int(vol.data.max())),
                "memory (int16)": f"{vol.data.nbytes / 2**20:.1f} MB",
            }
        )
        for w in vol.warnings:
            st.warning(w)
    with c2:
        st.markdown("**Non-identifying metadata** (whitelist; names, IDs, dates, institution are never read out)")
        st.json(vol.metadata)
    st.success("Continue with **1 Segment & Measure** in the sidebar.")

with st.expander("Privacy & resources"):
    st.markdown(
        f"""
* Patient tags are never displayed or sent anywhere; only pixel data + voxel spacing leave this module.
* LLM backend configured: **{SETTINGS.llm_backend}** ({'local - images never leave this Mac' if SETTINGS.llm_backend == 'ollama' else 'cloud - a warning is shown before sending'}).
* Heavy models (SAM2, TripoSR, local LLM) are loaded only when you press their button and released afterwards.
"""
    )
