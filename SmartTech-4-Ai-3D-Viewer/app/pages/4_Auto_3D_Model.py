"""Part b) 1..N DICOM slices -> 3D model with generative AI, plus the ill-posedness comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import trimesh

from ui_common import page_setup, require_volume, window_controls

from recon3d.dicom_io import Volume
from recon3d.llm.assistant import audit_plan, plan_reconstruction
from recon3d.llm.backends import make_backend
from recon3d.reconstruct import MIN_SLICES_FOR_VOLUME, apply_plan, choose_strategy, otsu_plan, scale_generated_mesh
from recon3d.segmentation import Cleanup, segment, suggest_range
from recon3d.triposr_runner import composite_on_grey, prepare_rgba, run_triposr, triposr_available
from recon3d.viz import display_mesh, mesh_figure, mesh_trace, to_patient
from recon3d.volume import compute_volumes, mesh_bytes
from recon3d.windowing import apply_window, overlay, to_pil

page_setup("Auto 3D Model")
vol = require_volume()
st.title("4 · Part b: 1…N slices → 3D model with generative AI")

st.markdown(
    f"""
How many slices you give the system decides what is *possible*:

| N slices | Strategy | Role of generative AI |
|---|---|---|
| ≥ {MIN_SLICES_FOR_VOLUME} | threshold + connected components + marching cubes | the **LLM plans** the pipeline (target, interval, filtering) from images + statistics; geometry is *measured* |
| 1 … {MIN_SLICES_FOR_VOLUME - 1} | segment the object on one slice → **TripoSR image-to-3D** | the model **generates** the missing third dimension from its learned shape prior |
"""
)

n_total = vol.shape[0]
c1, c2 = st.columns(2)
with c1:
    n_use = st.slider("Number of slices to use (N)", 1, n_total, n_total)
    centre = st.slider("Centre slice", 0, n_total - 1, int(st.session_state.get("seed", (n_total // 2,))[0]))
with c2:
    level, width = window_controls(vol, "auto")
z0 = int(np.clip(centre - n_use // 2, 0, n_total - n_use))
sub = Volume(vol.data[z0 : z0 + n_use], vol.spacing, vol.modality, vol.units, vol.metadata, [], None, vol.label, vol.direction)
strategy = choose_strategy(n_use)
st.info(f"Using slices {z0}–{z0 + n_use - 1} (N = {n_use}) → strategy **{strategy}**")

if strategy == "llm_plan_marching_cubes":
    backend = make_backend()
    ok, why = backend.available()
    st.caption(("Local LLM - images stay on this machine" if backend.is_local else "Cloud LLM - pixels are sent to the API") if ok else f"LLM unavailable ({why}) - Otsu fallback will be used.")
    if st.button("Generate 3D model automatically", type="primary"):
        plan_src, llm_info = "Otsu (classical fallback)", None
        plan = None
        if ok:
            with st.spinner("LLM inspects slices + histogram and writes a JSON plan…"):
                res, imgs = plan_reconstruction(backend, sub.data, sub.spacing, sub.units, sub.modality, sub.metadata.get("BodyPartExamined", ""), level, width, n_use)
            llm_info = dict(seconds=res.replies[-1].seconds if res.replies else 0, retried=res.retried, images=imgs, flags=[], rejected=None)
            if res.parsed is not None:
                flags = audit_plan(res.parsed, sub.data)
                if flags:
                    llm_info.update(flags=flags, rejected=res.parsed.model_dump())
                else:
                    plan, plan_src = res.parsed, f"{backend.name} / {backend.model}"
            else:
                llm_info["flags"] = [f"LLM plan invalid ({res.error})"]
        if plan is None:
            plan = otsu_plan(sub.data)
            if llm_info and llm_info["flags"]:
                plan_src = "Otsu (LLM plan rejected by guardrail)"
        with st.spinner("Thresholding, filtering components, marching cubes…"):
            rec = apply_plan(sub.data, sub.spacing, plan)
            otsu_rec = apply_plan(sub.data, sub.spacing, otsu_plan(sub.data))
        st.session_state["auto"] = dict(plan=plan, plan_src=plan_src, rec=rec, otsu=otsu_rec, llm=llm_info, z0=z0, n=n_use)
        st.rerun()

    auto = st.session_state.get("auto")
    if auto:
        plan, rec = auto["plan"], auto["rec"]
        st.subheader(f"Plan from {auto['plan_src']}")
        if auto["llm"] and auto["llm"]["flags"]:
            for f in auto["llm"]["flags"]:
                st.error("Guardrail: " + f)
            if auto["llm"]["rejected"]:
                with st.expander("Rejected LLM plan"):
                    st.json(auto["llm"]["rejected"])
        st.json(plan.model_dump())
        rows = [
            ("LLM/plan", f"[{plan.threshold_lower:.0f}, {plan.threshold_upper:.0f}]", rec.n_components_kept, rec.voxel_ml, rec.mesh_ml),
            ("Otsu baseline", f"[{otsu_plan(sub.data).threshold_lower:.0f}, max]", auto["otsu"].n_components_kept, auto["otsu"].voxel_ml, auto["otsu"].mesh_ml),
        ]
        st.table(pd.DataFrame(rows, columns=["plan", "interval", "components", "voxel ml", "mesh ml"]).round(2))
        a, b = st.columns(2)
        a.plotly_chart(mesh_figure([mesh_trace(to_patient(rec.mesh, vol.direction), "#e4572e", "LLM plan")], "LLM-planned reconstruction", 460), width="stretch")
        b.plotly_chart(mesh_figure([mesh_trace(to_patient(auto["otsu"].mesh, vol.direction), "#999999", "Otsu")], "Otsu baseline", 460), width="stretch")
        d1, d2 = st.columns(2)
        d1.download_button("Download STL", mesh_bytes(rec.mesh, "stl"), "auto_model.stl")
        d2.download_button("Download OBJ", mesh_bytes(rec.mesh, "obj"), "auto_model.obj")

else:
    ok, why = triposr_available()
    if not ok:
        st.error(why)
        st.stop()
    k = centre
    st.markdown(f"**Step 1 - segment the object on slice {k}** (click-free: we reuse your seed if it is on this slice, else the brightest region near the centre).")
    seed = st.session_state.get("seed")
    plane = vol.data[k]
    if seed is not None and seed[0] == k:
        s2 = seed[1:]
    else:
        s2 = tuple(int(v) for v in np.unravel_index(np.argmax(plane), plane.shape))
    lo_d, hi_d = suggest_range(plane, s2, vol.spacing[1:])
    lo, hi = st.slider("Intensity interval for the 2D object", float(vol.data.min()), float(vol.data.max()), (float(max(lo_d, vol.data.min())), float(min(hi_d, vol.data.max()))))
    m2 = segment(plane, s2, lo, hi, 8, vol.spacing[1:], Cleanup(fill_holes=True))
    u8 = apply_window(plane, level, width)
    aspect = vol.spacing[1] / vol.spacing[2]
    if not m2.any():
        st.warning("Empty 2D mask: adjust the interval or seed.")
        st.stop()
    rgba = prepare_rgba(u8, m2, aspect)
    a, b = st.columns(2)
    a.image(to_pil(overlay(u8, [(m2, (255, 60, 60))], seed=s2), aspect), caption="2D segmentation on the slice", width=300)
    b.image(composite_on_grey(rgba), caption="Clean RGBA object image fed to TripoSR (grey = transparent)", width=300)

    if st.button("Generate 3D with TripoSR (isolated process, ~15-60 s)", type="primary"):
        with st.spinner("TripoSR: DINO image tokens → transformer generates a triplane → density grid → marching cubes…"):
            try:
                out = run_triposr(composite_on_grey(rgba), tag=f"slice{k}")
            except Exception as exc:
                st.error(str(exc))
                st.stop()
        gen = trimesh.load(out["mesh"], force="mesh")
        gen_scaled, s = scale_generated_mesh(gen, m2, vol.spacing[1:])
        # ground truth: same seed and interval grown in 3D through all slices
        gt_mask = segment(vol.data, (k, *s2), lo, hi, 6, vol.spacing, Cleanup(fill_holes=True))
        gt = compute_volumes(gt_mask, vol.spacing)
        st.session_state["tripo"] = dict(out=out, gen=gen_scaled, scale=s, gt_mask=gt_mask, gt=gt, k=k)
        st.rerun()

    tr = st.session_state.get("tripo")
    if tr:
        out, gen, gt = tr["out"], tr["gen"], tr["gt"]
        st.subheader("Generated (from 1 slice) vs ground truth (full series)")
        gen_ml = abs(gen.volume) / 1000.0
        st.table(pd.DataFrame(
            [
                ("TripoSR from 1 slice (scaled to in-plane size)", round(gen_ml, 2), out["device_used"], f"{out['seconds_total']:.1f} s", f"{out['peak_rss_mb']:.0f} MB"),
                ("Region growing on all slices (measured)", round(gt.voxel_ml, 2), "-", "-", "-"),
            ],
            columns=["model", "volume (ml)", "device", "time", "peak RAM (child)"],
        ))
        err = 100 * (gen_ml - gt.voxel_ml) / max(gt.voxel_ml, 1e-9)
        st.write(f"Volume error of the generated model: **{err:+.0f} %**.")
        a, b = st.columns(2)
        a.plotly_chart(mesh_figure([mesh_trace(gen, "#8e44ad", "TripoSR")], "Generated from ONE slice", 460), width="stretch")
        gt_mesh = to_patient(display_mesh(tr["gt_mask"], vol.spacing), vol.direction)
        b.plotly_chart(mesh_figure([mesh_trace(gt_mesh, "#2e86de", "ground truth")], "Ground truth from ALL slices", 460), width="stretch")
        st.warning(
            "Why they differ: a single cross-section is consistent with infinitely many 3D shapes (an inverse problem with "
            "no unique solution). TripoSR fills the missing depth from a shape prior learned on everyday objects - the result "
            "looks plausible but is **hallucinated** and has no diagnostic value. Only the in-plane size is real (we used it "
            "to scale the mesh)."
        )
        c1, c2 = st.columns(2)
        c1.download_button("Download generated STL", mesh_bytes(gen, "stl"), "triposr.stl")
        c2.download_button("Download generated OBJ", mesh_bytes(gen, "obj"), "triposr.obj")
