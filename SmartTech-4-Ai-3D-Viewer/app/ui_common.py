"""Streamlit helpers shared by all pages: state, sidebar, interactive slice viewer."""
from __future__ import annotations

import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

import recon3d.config  # noqa: F401  (exports cache env vars before anything heavy is imported)
from recon3d.dicom_io import Volume
from recon3d.resources import peak_rss_mb, rss_mb, system_memory
from recon3d.windowing import CT_PRESETS, apply_window, auto_window, overlay, to_pil

MASK_COLORS = {
    "classical": (230, 60, 60),
    "sam2": (60, 140, 255),
    "llm": (60, 200, 90),
}
AXIS_NAMES = {0: "native slices", 1: "reformat (rows)", 2: "reformat (columns)"}


def page_setup(title: str) -> None:
    st.set_page_config(page_title=title, layout="wide")
    for key, default in (("vol", None), ("seed", None), ("seg", None), ("sam2", None), ("llm", None)):
        st.session_state.setdefault(key, default)
    sidebar_status()


def sidebar_status() -> None:
    vol: Volume | None = st.session_state.get("vol")
    with st.sidebar:
        st.markdown("### Dataset")
        if vol is None:
            st.info("No dataset loaded - go to **Home**.")
        else:
            st.write(f"**{vol.label}**")
            st.caption(
                f"{vol.modality} · {vol.shape[0]}×{vol.shape[1]}×{vol.shape[2]} voxels · "
                f"spacing {vol.spacing[0]:.2f}×{vol.spacing[1]:.2f}×{vol.spacing[2]:.2f} mm · units {vol.units}"
            )
            if st.session_state.get("seed") is not None:
                st.caption(f"Seed (z, y, x): {st.session_state['seed']}")
        avail, total = system_memory()
        st.markdown("### Memory")
        st.caption(f"App process: {rss_mb():.0f} MB (peak {peak_rss_mb():.0f} MB)\n\nMachine: {avail:.1f} of {total:.0f} GB free")


def require_volume() -> Volume:
    vol = st.session_state.get("vol")
    if vol is None:
        st.warning("Load a dataset on the **Home** page first.")
        st.stop()
    return vol


def get_plane(data: np.ndarray, axis: int, index: int) -> np.ndarray:
    """2D plane through a (z, y, x) array perpendicular to ``axis``."""
    return np.take(data, index, axis=axis)


def plane_aspect(spacing: tuple[float, float, float], axis: int) -> float:
    """Vertical/horizontal pixel size ratio of the displayed plane (true proportions)."""
    dz, dy, dx = spacing
    return {0: dy / dx, 1: dz / dx, 2: dz / dy}[axis]


def plane_to_voxel(axis: int, index: int, r: int, c: int) -> tuple[int, int, int]:
    """Map (row, col) in the displayed plane back to a (z, y, x) voxel index."""
    if axis == 0:
        return (index, r, c)
    if axis == 1:
        return (r, index, c)
    return (r, c, index)


def voxel_to_plane(axis: int, zyx: tuple[int, int, int]) -> tuple[int, tuple[int, int]]:
    z, y, x = zyx
    return {0: (z, (y, x)), 1: (y, (z, x)), 2: (x, (z, y))}[axis]


def window_controls(vol: Volume, key: str) -> tuple[float, float]:
    """Window/level selector: CT presets in HU, percentile auto-window for MR."""
    options = (list(CT_PRESETS) if vol.is_ct else []) + ["Auto (percentiles)", "Custom"]
    choice = st.selectbox("Window preset", options, key=f"{key}_wpreset")
    if choice in CT_PRESETS:
        return CT_PRESETS[choice]
    auto = auto_window(vol.data)
    if choice == "Custom":
        c1, c2 = st.columns(2)
        level = c1.number_input("Level", value=float(round(auto[0])), key=f"{key}_wl")
        width = c2.number_input("Width", value=float(round(auto[1])), min_value=1.0, key=f"{key}_ww")
        return level, width
    return auto


def slice_viewer(
    vol: Volume,
    key: str,
    masks: list[tuple[np.ndarray | None, tuple[int, int, int]]] | None = None,
    clickable: bool = True,
    display_width: int = 560,
) -> tuple[int, int, tuple[int, int, int] | None]:
    """Interactive slice viewer with mask overlay; returns (axis, index, clicked voxel)."""
    c1, c2 = st.columns([1, 1])
    with c1:
        axis = st.radio("Plane", [0, 1, 2], format_func=lambda a: AXIS_NAMES[a], horizontal=True, key=f"{key}_axis")
    with c2:
        level, width = window_controls(vol, key)
    n = vol.shape[axis]
    seed = st.session_state.get("seed")
    default_idx = voxel_to_plane(axis, seed)[0] if seed is not None else n // 2
    idx = st.slider("Slice", 0, n - 1, int(default_idx), key=f"{key}_idx_{axis}")
    plane = get_plane(vol.data, axis, idx)
    gray = apply_window(plane, level, width)
    plane_masks = [(get_plane(m, axis, idx), col) for m, col in (masks or []) if m is not None]
    seed_rc = None
    if seed is not None:
        s_idx, s_rc = voxel_to_plane(axis, seed)
        seed_rc = s_rc if s_idx == idx else None
    rgb = overlay(gray, plane_masks, seed=seed_rc)
    img = to_pil(rgb, aspect=plane_aspect(vol.spacing, axis))
    disp_w = min(display_width, max(img.size[0], 256))
    clicked = None
    if clickable:
        res = streamlit_image_coordinates(img, width=disp_w, key=f"{key}_click_{axis}_{idx}")
        if res is not None:
            r = int(res["y"] / res["height"] * plane.shape[0])
            c = int(res["x"] / res["width"] * plane.shape[1])
            r = min(max(r, 0), plane.shape[0] - 1)
            c = min(max(c, 0), plane.shape[1] - 1)
            clicked = plane_to_voxel(axis, idx, r, c)
    else:
        st.image(img, width=disp_w)
    st.caption(
        f"{AXIS_NAMES[axis]} {idx + 1}/{n} · value range on slice {int(plane.min())}..{int(plane.max())} {vol.units}"
    )
    return axis, idx, clicked
