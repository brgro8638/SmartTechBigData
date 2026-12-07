"""Part a) classical interactive segmentation (2D + 3D) and two volume methods."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import streamlit as st

from ui_common import MASK_COLORS, page_setup, require_volume, slice_viewer

from recon3d.segmentation import Cleanup, segment, suggest_range
from recon3d.viz import display_mesh, mesh_figure, mesh_trace, to_patient
from recon3d.volume import compute_volumes, mask_to_mesh, mesh_bytes

page_setup("Segment & Measure")
vol = require_volume()
st.title("1 · Segment & measure")
st.caption(
    "Click a voxel inside the structure to set the seed, adjust the intensity interval, then grow the region "
    "in the current slice (2D) or through the whole volume (3D)."
)

seg = st.session_state.get("seg")
left, right = st.columns([3, 2])

with left:
    masks = [(seg["mask"], MASK_COLORS["classical"])] if seg else []
    axis, idx, clicked = slice_viewer(vol, "seg", masks=masks)
    if clicked is not None and clicked != st.session_state.get("seed"):
        st.session_state["seed"] = clicked
        # a fresh seed suggests a fresh interval (classical seed statistics, not AI)
        lo, hi = suggest_range(vol.data, clicked, vol.spacing)
        vmin, vmax = float(vol.data.min()), float(vol.data.max())
        st.session_state["seg_range_slider"] = (max(float(lo), vmin), min(float(hi), vmax))
        st.rerun()

with right:
    seed = st.session_state.get("seed")
    st.subheader("Parameters")
    if seed is None:
        st.info("Click on the image to place a seed.")
    else:
        st.write(f"Seed (z, y, x) = {seed}, value = {int(vol.data[seed])} {vol.units}")

    vmin, vmax = float(vol.data.min()), float(vol.data.max())
    # Streamlit drops widget state on page change: keep a copy and accept values from other pages.
    if "seg_range_pending" in st.session_state:
        st.session_state["seg_range_slider"] = st.session_state.pop("seg_range_pending")
    elif "seg_range_slider" not in st.session_state:
        st.session_state["seg_range_slider"] = st.session_state.get("seg_range_saved", (vmin + 0.5 * (vmax - vmin), vmax))
    lo_s, hi_s = st.session_state["seg_range_slider"]
    st.session_state["seg_range_slider"] = (float(np.clip(lo_s, vmin, vmax)), float(np.clip(hi_s, vmin, vmax)))
    lo, hi = st.slider(
        f"Intensity interval ({vol.units})",
        min_value=vmin,
        max_value=vmax,
        step=1.0,
        key="seg_range_slider",
        help="Voxels inside this interval AND connected to the seed are included (region-growing predicate).",
    )
    st.session_state["seg_range_saved"] = (lo, hi)

    mode = st.radio("Mode", ["3D (whole volume)", "2D (current slice only)"], horizontal=True)
    is3d = mode.startswith("3D")
    conn = st.radio(
        "Connectivity",
        [6, 18, 26] if is3d else [4, 8],
        horizontal=True,
        help="6 = faces only (conservative, fewer leaks); 26 = faces+edges+corners (follows thin oblique vessels, leaks more easily).",
    )
    c1, c2 = st.columns(2)
    opening = c1.number_input("Opening radius (mm)", 0.0, 10.0, 0.0, 0.5, help="Cuts thin bridges = leaks.")
    closing = c2.number_input("Closing radius (mm)", 0.0, 10.0, 0.0, 0.5, help="Bridges small gaps.")
    fill = st.checkbox("Fill holes", value=True)
    zr = None
    if is3d:
        n0 = vol.shape[0]
        zr = st.slider("Limit to native slice range", 0, n0 - 1, (0, n0 - 1), help="Stops leaks along the slice axis.")
        if zr == (0, n0 - 1):
            zr = None

    run = st.button("Run region growing", type="primary", disabled=seed is None)
    if run and seed is not None:
        t0 = time.perf_counter()
        cleanup = Cleanup(opening_mm=opening, closing_mm=closing, fill_holes=fill)
        if is3d:
            mask = segment(vol.data, seed, lo, hi, conn, vol.spacing, cleanup, z_range=zr)
        else:
            # 2D: grow inside the displayed plane, then embed into an otherwise empty 3D mask
            from ui_common import get_plane, voxel_to_plane

            p_idx, rc = voxel_to_plane(axis, seed)
            if p_idx != idx:
                st.warning("The seed is not on the displayed slice - 2D growing uses the seed's slice.")
            plane = get_plane(vol.data, axis, p_idx)
            sp = {0: vol.spacing[1:], 1: (vol.spacing[0], vol.spacing[2]), 2: vol.spacing[:2]}[axis]
            m2 = segment(plane, rc, lo, hi, conn, sp, cleanup)
            mask = np.zeros(vol.shape, dtype=bool)
            sl = [slice(None)] * 3
            sl[axis] = p_idx
            mask[tuple(sl)] = m2
        elapsed = time.perf_counter() - t0
        st.session_state["seg"] = dict(
            mask=mask,
            mode="3D" if is3d else "2D",
            axis=axis,
            params=dict(lo=lo, hi=hi, connectivity=conn, opening_mm=opening, closing_mm=closing, fill_holes=fill, z_range=zr),
            seconds=elapsed,
        )
        st.session_state["sam2"] = None  # comparisons must be redone for a new mask
        st.rerun()

seg = st.session_state.get("seg")
if seg and seg["mask"].any():
    mask = seg["mask"]
    st.divider()
    if seg["mode"] == "2D":
        dz, dy, dx = vol.spacing
        px_area = {0: dy * dx, 1: dz * dx, 2: dz * dy}[seg["axis"]]
        st.subheader("2D result")
        st.write(
            f"Area = {mask.sum()} px × {px_area:.3f} mm² = **{mask.sum() * px_area / 100:.2f} cm²** "
            f"(a single slice has no volume - switch to 3D mode for ml)."
        )
    else:
        st.subheader("Volume - two independent methods")
        t0 = time.perf_counter()
        res = compute_volumes(mask, vol.spacing)
        t_vol = time.perf_counter() - t0
        seg["volumes"] = res
        df = pd.DataFrame(
            {
                "method": ["(i) voxel count × voxel volume", "(ii) marching-cubes mesh (divergence theorem)"],
                "volume (ml = cm³)": [round(res.voxel_ml, 3), round(res.mesh_ml, 3)],
                "detail": [
                    f"{res.n_voxels:,} voxels × {vol.voxel_volume_mm3:.4f} mm³",
                    f"closed surface: {res.watertight}",
                ],
            }
        )
        st.table(df)
        st.write(
            f"Difference mesh - voxel: **{res.diff_ml:+.3f} ml ({res.diff_pct:+.1f} %)** · "
            f"segmentation {seg['seconds']:.2f} s · volume {t_vol:.2f} s"
        )
        with st.expander("Why do the two volumes differ? (partial-volume effect)"):
            st.markdown(
                """
* A boundary voxel is partly tissue, partly background; the scanner records an **average** value.
  The threshold then makes an all-or-nothing decision, so the voxel mask is a *staircase* around the true surface.
* **Voxel counting** sums whole cubes → over-estimates where the staircase sticks out, under-estimates where it cuts in.
* **Marching cubes** places vertices *between* voxel centres (at iso-level 0.5) and chamfers corners → usually slightly **smaller**
  for a binary mask. The thinner the structure relative to the voxel size (e.g. vessels, 2–3 voxels wide), the larger the
  relative difference - the surface-to-volume ratio is high.
* On the phantom the analytic volume lies between / close to both; that is the validation (see `tests/test_core.py`).
"""
            )

        st.subheader("3D model")
        smooth = st.slider("Display smoothing (Gaussian σ, voxels)", 0.0, 2.0, 0.8, 0.1)
        dmesh = to_patient(display_mesh(mask, vol.spacing, smooth), vol.direction)
        traces = [mesh_trace(dmesh, color="#d9534f", name="classical")]
        sam2 = st.session_state.get("sam2")
        if sam2 is not None and st.checkbox("Overlay SAM2 mask (blue, transparent)", value=False):
            traces.append(mesh_trace(to_patient(display_mesh(sam2["mask"], vol.spacing, smooth), vol.direction), "#3b82f6", "SAM2", 0.4))
        st.plotly_chart(mesh_figure(traces), width="stretch")
        st.caption("Patient axes (DICOM LPS): +z points to the head. Drag to rotate, scroll to zoom.")

        full_mesh = mask_to_mesh(mask, vol.spacing, smooth_sigma_vox=0.0)
        c1, c2 = st.columns(2)
        c1.download_button("Download STL", mesh_bytes(full_mesh, "stl"), "segmentation.stl", "model/stl")
        c2.download_button("Download OBJ", mesh_bytes(full_mesh, "obj"), "segmentation.obj", "text/plain")

    # Per-slice area profile: makes leaks visible as sudden jumps
    areas = mask.reshape(mask.shape[0], -1).sum(axis=1) * vol.spacing[1] * vol.spacing[2] / 100
    if seg["mode"] == "3D":
        from recon3d.viz import per_slice_chart

        st.plotly_chart(per_slice_chart(areas, "Segmented area per native slice (sudden jumps often = leak)", "cm²"), width="stretch")
elif seg is not None:
    st.warning("Empty mask: the seed value is outside the interval. Widen the interval or move the seed.")
