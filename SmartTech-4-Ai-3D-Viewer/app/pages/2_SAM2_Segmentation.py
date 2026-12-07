"""Part a) AI improvement #1: SAM2 promptable segmentation propagated through slices."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ui_common import MASK_COLORS, page_setup, require_volume, slice_viewer, window_controls

from recon3d.metrics import dice, jaccard, per_slice_dice
from recon3d.resources import macos_major, pick_device
from recon3d.sam2_seg import box_from_mask, sam2_available, sam2_propagate
from recon3d.viz import display_mesh, mesh_figure, mesh_trace, per_slice_chart, to_patient
from recon3d.volume import compute_volumes
from recon3d.windowing import apply_window

page_setup("SAM2 Segmentation")
vol = require_volume()
st.title("2 · SAM2 promptable segmentation (AI)")
st.markdown(
    """
SAM2 receives **your seed click as a point prompt** on the seed slice, segments the object there (2D), and then
treats the slices as video frames: its **memory bank** carries the object from slice to slice in both directions (3D).
*SAM2 is a promptable foundation model - it outputs masks; it is not generative.*
"""
)
ok, why = sam2_available()
if not ok:
    st.error(why)
    st.stop()

seed = st.session_state.get("seed")
seg = st.session_state.get("seg")
if seed is None:
    st.warning("Place a seed on page **1 Segment & Measure** first (SAM2 uses the same click).")
    st.stop()

nz = vol.shape[0]
c1, c2 = st.columns([1, 1])
with c1:
    st.markdown("**Prompt**")
    use_box = st.checkbox(
        "Add a box prompt from the classical mask on the seed slice",
        value=False,
        disabled=seg is None,
        help="A box removes ambiguity (SAM2 might otherwise pick a larger or smaller 'object' around the click).",
    )
    default_half = min(20, nz)
    z_range = st.slider("Propagation range (native slices)", 0, nz - 1, (max(0, seed[0] - default_half), min(nz - 1, seed[0] + default_half)))
    if not (z_range[0] <= seed[0] <= z_range[1]):
        st.error("The seed slice must be inside the range.")
        st.stop()
with c2:
    st.markdown("**Image fed to SAM2** (SAM2 sees 8-bit images, not HU - the window matters)")
    level, width = window_controls(vol, "sam2")
    device = pick_device(mps_needs_macos=15)
    device_note = device.upper() + (" (Metal bug in PyTorch on macOS 14 - see resources.pick_device)" if 0 < macos_major() < 15 else "")
    n_frames = z_range[1] - z_range[0] + 1
    st.caption(f"Device: {device_note}. Expect ~2 s per slice on CPU → about {2 * n_frames:.0f} s for {n_frames} slices.")

if st.button("Run SAM2 (loads the model, then frees it)", type="primary"):
    u8 = apply_window(vol.data, level, width)  # uint8: 1 byte/voxel instead of 2 (int16)
    box = None
    if use_box and seg is not None:
        box = box_from_mask(seg["mask"][seed[0]])
    with st.spinner("SAM2: encoding frames and propagating the memory bank through the slices…"):
        try:
            res = sam2_propagate(u8, seed, z_range=z_range, box=box)
        except Exception as exc:  # show, don't crash the app
            st.error(f"SAM2 failed: {exc}")
            st.stop()
    st.session_state["sam2"] = dict(
        mask=res.mask, seed_slice_mask=res.seed_slice_mask, seconds=res.seconds, device=res.device,
        peak_mb=res.peak_rss_mb, z_range=res.z_range, box=box, notes=res.notes,
    )
    st.rerun()

sam = st.session_state.get("sam2")
if sam is None:
    st.stop()

for n in sam["notes"]:
    st.warning(n)
st.success(f"SAM2 finished in {sam['seconds']:.1f} s on {sam['device']} · process peak RAM {sam['peak_mb']:.0f} MB · model released.")

masks = [(sam["mask"], MASK_COLORS["sam2"])]
if seg is not None:
    masks.insert(0, (seg["mask"], MASK_COLORS["classical"]))
st.caption("Red = classical region growing · Blue = SAM2 · overlap appears purple.")
slice_viewer(vol, "sam2view", masks=masks, clickable=False)

st.subheader("Agreement with the classical mask")
if seg is None or seg.get("mode") != "3D":
    st.info("Run a **3D** classical segmentation on page 1 to compare (Dice + volumes).")
    st.stop()

cl = seg["mask"]
z0, z1 = sam["z_range"]
cl_in = np.zeros_like(cl)
cl_in[z0 : z1 + 1] = cl[z0 : z1 + 1]  # fair comparison: SAM2 only saw this slab
v_cl = compute_volumes(cl_in, vol.spacing)
v_sam = compute_volumes(sam["mask"], vol.spacing)
rows = [
    ("Dice (3D, within propagation range)", f"{dice(cl_in, sam['mask']):.3f}"),
    ("Jaccard / IoU", f"{jaccard(cl_in, sam['mask']):.3f}"),
    ("Dice on the seed slice only (pure 2D)", f"{dice(cl[seed[0]], sam['seed_slice_mask']):.3f}"),
    ("Classical volume (voxel / mesh, ml)", f"{v_cl.voxel_ml:.2f} / {v_cl.mesh_ml:.2f}"),
    ("SAM2 volume (voxel / mesh, ml)", f"{v_sam.voxel_ml:.2f} / {v_sam.mesh_ml:.2f}"),
    ("Volume difference SAM2 − classical", f"{v_sam.voxel_ml - v_cl.voxel_ml:+.2f} ml ({100 * (v_sam.voxel_ml - v_cl.voxel_ml) / max(v_cl.voxel_ml, 1e-9):+.1f} %)"),
]
st.table(pd.DataFrame(rows, columns=["metric", "value"]))
st.caption(
    "Dice = 2|A∩B| / (|A|+|B|). Neither mask is ground truth on patient data - Dice measures agreement, not correctness. "
    "On the phantom, compare both with the analytic volume instead."
)
psd = per_slice_dice(cl_in[z0 : z1 + 1], sam["mask"][z0 : z1 + 1])
fig = per_slice_chart(psd, f"Per-slice Dice (slices {z0}-{z1}) - drops show where the memory propagation drifts", "Dice")
fig.update_xaxes(tickvals=list(range(0, len(psd), max(1, len(psd) // 10))), ticktext=[str(z0 + i) for i in range(0, len(psd), max(1, len(psd) // 10))])
st.plotly_chart(fig, width="stretch")

if st.checkbox("Show 3D meshes side by side"):
    a, b = st.columns(2)
    a.plotly_chart(mesh_figure([mesh_trace(to_patient(display_mesh(cl_in, vol.spacing), vol.direction), "#d9534f", "classical")], "Classical", 420), width="stretch")
    b.plotly_chart(mesh_figure([mesh_trace(to_patient(display_mesh(sam["mask"], vol.spacing), vol.direction), "#3b82f6", "SAM2")], "SAM2", 420), width="stretch")
