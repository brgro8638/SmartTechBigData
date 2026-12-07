"""Plotly figures: interactive 3D meshes and small charts."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import trimesh

MAX_FACES_DISPLAY = 120_000  # browser stays responsive below roughly this many triangles


def display_mesh(mask: np.ndarray, spacing: tuple[float, float, float], smooth: float = 0.8) -> trimesh.Trimesh:
    """A lighter mesh for display only: coarser marching-cubes step for big masks."""
    from .volume import mask_to_mesh

    n = int(np.count_nonzero(mask))
    step = 1 if n < 300_000 else 2 if n < 2_000_000 else 3
    return mask_to_mesh(mask, spacing, smooth_sigma_vox=smooth, step_size=step)


def to_patient(mesh: trimesh.Trimesh, direction: np.ndarray | None) -> trimesh.Trimesh:
    """Rotate a mesh from array axes into DICOM patient axes (LPS: +z = head)."""
    if direction is None or len(mesh.faces) == 0:
        return mesh
    T = np.eye(4)
    T[:3, :3] = direction
    out = mesh.copy()
    out.apply_transform(T)
    return out


def mesh_trace(mesh: trimesh.Trimesh, color: str = "#d9534f", name: str = "mesh", opacity: float = 1.0) -> go.Mesh3d:
    if len(mesh.faces) > MAX_FACES_DISPLAY:
        # uniform face subsampling is crude but dependency-free; only used for display
        idx = np.linspace(0, len(mesh.faces) - 1, MAX_FACES_DISPLAY).astype(int)
        faces = mesh.faces[idx]
    else:
        faces = mesh.faces
    v = mesh.vertices
    return go.Mesh3d(
        x=v[:, 0], y=v[:, 1], z=v[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color=color, opacity=opacity, name=name, flatshading=False,
        lighting=dict(ambient=0.35, diffuse=0.8, specular=0.3, roughness=0.6),
        lightposition=dict(x=100, y=200, z=300),
        showlegend=True,
    )


def mesh_figure(traces: list[go.Mesh3d], title: str = "", height: int = 520) -> go.Figure:
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title,
        height=height,
        margin=dict(l=0, r=0, t=30 if title else 0, b=0),
        scene=dict(aspectmode="data", xaxis_title="x (mm)", yaxis_title="y (mm)", zaxis_title="z (mm)"),
        legend=dict(x=0, y=1),
    )
    return fig


def per_slice_chart(values: np.ndarray, title: str, ylabel: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=np.arange(len(values)), y=values, mode="lines+markers"))
    fig.update_layout(title=title, height=260, margin=dict(l=40, r=10, t=40, b=30), xaxis_title="slice", yaxis_title=ylabel)
    return fig
