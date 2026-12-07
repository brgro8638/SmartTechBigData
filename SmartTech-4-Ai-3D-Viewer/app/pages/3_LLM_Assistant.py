"""Part a) AI improvement #2 (generative): vision-LLM reviews the mask, human applies the advice."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ui_common import page_setup, require_volume, window_controls

from recon3d.llm.assistant import audit_assessment, automatic_checks, reference_for, review_segmentation
from recon3d.llm.backends import make_backend
from recon3d.resources import measure
from recon3d.segmentation import suggest_range
from recon3d.volume import compute_volumes

page_setup("LLM Assistant")
vol = require_volume()
st.title("3 · Vision-LLM assistant (generative AI)")
st.markdown(
    """
A **generative** vision-language model looks at key slices with your mask outline plus numbers we measured
(spacing, volumes, intensity statistics inside/outside the mask, area per slice) and returns **structured JSON**:
quality, suspected leaks / under-segmentation with slice numbers, a suggested intensity interval, and whether
the volume is anatomically plausible. **You decide** whether to apply the suggestion (human-in-the-loop).

*Limits:* the LLM can hallucinate, cannot read exact pixel values, and has no ground truth - treat it as a second
opinion, never as a measurement.
"""
)

seg = st.session_state.get("seg")
if seg is None or seg.get("mode") != "3D" or not seg["mask"].any():
    st.warning("Run a **3D** segmentation on page 1 first - the assistant reviews that mask.")
    st.stop()

backend_name = st.radio("Backend", ["ollama", "anthropic"], horizontal=True, index=0 if make_backend().name == "ollama" else 1)
backend = make_backend(backend_name)
ok, why = backend.available()
if backend.is_local:
    st.success(f"Local inference ({why if ok else backend.model}): images never leave this Mac.")
else:
    st.warning(
        "Cloud backend: the rendered key slices (pixels only) and the numbers listed below will be sent to the "
        "Anthropic API. No DICOM tags, names, IDs or dates are sent."
    )
if not ok:
    st.error(f"Assistant disabled: {why}")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    intended = st.text_input("What are you trying to segment? (optional, helps the review)", value=st.session_state.get("llm_intended", ""))
    st.session_state["llm_intended"] = intended
with c2:
    level, width = window_controls(vol, "llm")

consent = True
if not backend.is_local:
    consent = st.checkbox("I understand that pixel data will be sent to a cloud API.")

if st.button("Ask the assistant", type="primary", disabled=not consent):
    vols = seg.get("volumes") or compute_volumes(seg["mask"], vol.spacing)
    with st.spinner(f"{backend.name}: generating a structured review (local models need ~1-3 min on 8 GB RAM)…"):
        with measure() as m:
            res, images = review_segmentation(
                backend, vol.data, seg["mask"], vol.spacing, vol.units, vol.modality,
                vol.metadata.get("BodyPartExamined", ""), level, width,
                (seg["params"]["lo"], seg["params"]["hi"]),
                {"voxel": vols.voxel_ml, "mesh": vols.mesh_ml}, intended,
                seed_value=float(vol.data[st.session_state["seed"]]) if st.session_state.get("seed") else None,
            )
    st.session_state["llm"] = dict(result=res, images=images, seconds=m.seconds, peak=m.peak_mb, backend=backend.name, model=backend.model)
    st.rerun()

llm = st.session_state.get("llm")
if llm is None:
    st.stop()

res = llm["result"]
with st.expander("What exactly was sent (images + prompt)"):
    st.image(llm["images"][0], caption="Image 1: key slices with mask contour")
    st.image(llm["images"][1], caption="Image 2: projection with mask outline")
    st.code(res.prompt_text)

a = res.parsed or res.unchecked
if a is None:
    st.error(f"No valid answer: {res.error}")
    for r in res.replies:
        st.code(r.text[:3000])
    st.stop()
if res.parsed is None:
    st.warning(f"{res.error} Showing the last answer anyway - the guardrails below catch the problem.")

tok = res.replies[-1]
st.caption(
    f"{llm['backend']} · {llm['model']} · {llm['seconds']:.1f} s · tokens in/out {tok.input_tokens}/{tok.output_tokens}"
    + (" · needed one retry" if res.retried else "")
)
vols = seg.get("volumes") or compute_volumes(seg["mask"], vol.spacing)
seed = st.session_state.get("seed")
seed_value = float(vol.data[seed]) if seed is not None else float(np.median(vol.data[seg["mask"]]))
fallback = suggest_range(vol.data, seed, vol.spacing) if seed is not None else (seg["params"]["lo"], seg["params"]["hi"])
auto_flags = automatic_checks(vol.data, seg["mask"], vol.spacing)
audit = audit_assessment(a, vols.voxel_ml, seed_value, auto_flags, (float(fallback[0]), float(fallback[1])))

left, right = st.columns(2)
with left:
    st.markdown("#### What the LLM said")
    q_color = {"good": "green", "acceptable": "orange", "poor": "red"}[a.quality]
    st.markdown(f"Quality: :{q_color}[**{a.quality}**] · confidence {a.confidence}")
    st.write(f"**Observations:** {a.observations}")
    st.write(f"**Structure:** {a.structure_identified}")
    st.write(f"**Volume report:** {a.volume_report}")
    st.write(f"**Plausibility:** {a.volume_plausibility} (typical {a.typical_volume_ml_low:g}–{a.typical_volume_ml_high:g} ml according to the LLM)")
    if a.issues:
        st.table(pd.DataFrame([{"kind": i.kind, "slices": ", ".join(map(str, i.slices)), "description": i.description} for i in a.issues]))
with right:
    st.markdown("#### After guardrails (checked in code)")
    st.write(f"Measured volume: **{vols.voxel_ml:.2f} ml** → effective plausibility: **{audit.effective_plausibility}**")
    ref = reference_for(a.structure_identified)
    if ref:
        st.caption(f"Reference table: {ref[0]} = {ref[1][0]}–{ref[1][1]} ml")
    st.markdown("**Automatic checks:**")
    for f in auto_flags:
        st.write("• " + f)
    if audit.flags:
        st.markdown("**Contradictions / hallucinations caught:**")
        for f in audit.flags:
            st.error(f)
    else:
        st.success("No contradictions between the LLM answer and the measurements.")

st.markdown("### Suggested intensity interval (human-in-the-loop)")
cur = (seg["params"]["lo"], seg["params"]["hi"])
st.write(
    f"Current: **[{cur[0]:.0f}, {cur[1]:.0f}]** → offered: **[{audit.safe_range[0]:.0f}, {audit.safe_range[1]:.0f}]** {vol.units} "
    f"(source: {audit.range_source})"
)
st.caption(a.range_rationale)
if st.button("Apply this interval and re-run on page 1"):
    vmin, vmax = float(vol.data.min()), float(vol.data.max())
    st.session_state["seg_range_pending"] = (max(audit.safe_range[0], vmin), min(audit.safe_range[1], vmax))
    st.session_state["llm_applied_from"] = cur
    st.switch_page("pages/1_Segment_and_Measure.py")
