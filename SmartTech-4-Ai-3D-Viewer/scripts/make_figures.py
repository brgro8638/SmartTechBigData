"""Run the whole pipeline on the phantom and the real MR data and save figures + numbers."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from recon3d.config import PROJECT_ROOT  # noqa: E402
from recon3d.dicom_io import Volume, list_series, load_series, resample_inplane  # noqa: E402
from recon3d.metrics import dice, per_slice_dice  # noqa: E402
from recon3d.phantom import PhantomSpec, ensure_phantom  # noqa: E402
from recon3d.resources import measure, peak_rss_mb  # noqa: E402
from recon3d.segmentation import Cleanup, segment  # noqa: E402
from recon3d.viz import display_mesh, to_patient  # noqa: E402
from recon3d.volume import compute_volumes  # noqa: E402
from recon3d.windowing import CT_PRESETS, apply_window, auto_window, overlay  # noqa: E402

FIG = PROJECT_ROOT / "docs" / "figures"
RESULTS = PROJECT_ROOT / "docs" / "results.json"
FIG.mkdir(parents=True, exist_ok=True)

# Cases used in the report: seeds and intervals found by inspecting the data (see THEORY.md, section 14)
MRA = dict(key="subtraktion", factor=2, seed=(6, 159, 141), lo=2000, hi=4095, conn=26, sam2_range=(0, 30))
VENT = dict(key="DUAL_TSE", echo_min=50, factor=2, seed=(20, 157, 149), lo=550, hi=4000, conn=6, sam2_range=(10, 26))


def load_results() -> dict:
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save_results(r: dict) -> None:
    RESULTS.write_text(json.dumps(r, indent=2, default=float))


def load_case(key: str, factor: int, echo_min: float | None = None) -> Volume:
    for s in list_series(PROJECT_ROOT / "data" / "dicoms"):
        if key in s.label:
            v = load_series(s.files, s.label)
            if echo_min is not None and float(v.metadata.get("EchoTime", 0)) < echo_min:
                continue
            return resample_inplane(v, factor)
    raise FileNotFoundError(key)


def phantom() -> Volume:
    from recon3d.dicom_io import load_folder

    return load_folder(ensure_phantom())


def seed_for(center_mm, spacing):
    return tuple(int(c / s) for c, s in zip(center_mm, spacing))


# ------------------------------------------------------------------ drawing helpers
def show(ax, img, title="", aspect=1.0):
    ax.imshow(img, cmap="gray" if img.ndim == 2 else None, aspect=aspect)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def render_mesh(ax, mesh, color=(0.85, 0.3, 0.3), title="", elev=15, azim=-60, max_faces=40000):
    faces = mesh.faces
    if len(faces) > max_faces:
        faces = faces[np.linspace(0, len(faces) - 1, max_faces).astype(int)]
    tris = mesh.vertices[faces]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([0.3, -0.5, 0.8])
    shade = 0.35 + 0.65 * np.clip(n @ (light / np.linalg.norm(light)), 0, 1)
    cols = np.clip(np.outer(shade, color), 0, 1)
    ax.add_collection3d(Poly3DCollection(tris, facecolors=cols, edgecolor="none"))
    mn, mx = mesh.vertices.min(0), mesh.vertices.max(0)
    c, r = (mn + mx) / 2, (mx - mn).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1, 1, 1), zoom=1.45)  # matplotlib's default 3D camera leaves wide margins
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    # trim white margins (3D axes leave a lot) so the slides can show the figure larger
    from PIL import Image, ImageChops

    im = Image.open(FIG / name).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    if bbox:
        pad = 12
        im.crop((max(bbox[0] - pad, 0), max(bbox[1] - pad, 0), min(bbox[2] + pad, im.width), min(bbox[3] + pad, im.height))).save(FIG / name)
    print("saved", name)


# ------------------------------------------------------------------ stage: classical
def stage_classical(res: dict) -> None:
    spec = PhantomSpec()
    ph = phantom()
    out = {}
    masks = {}
    for name, c, hu, truth in [
        ("sphere", spec.sphere_center_mm, spec.sphere_hu, spec.sphere_volume_ml),
        ("ellipsoid", spec.ellipsoid_center_mm, spec.ellipsoid_hu, spec.ellipsoid_volume_ml),
    ]:
        s = seed_for(c, ph.spacing)
        rows = {}
        for label, lo in [("midpoint threshold", (spec.background_hu + hu) / 2), ("narrow seed range", hu - 2 * spec.noise_sd)]:
            with measure() as m:
                mask = segment(ph.data, s, lo, 3000, 6, ph.spacing, Cleanup())
            v = compute_volumes(mask, ph.spacing)
            rows[label] = dict(lo=lo, voxel_ml=v.voxel_ml, mesh_ml=v.mesh_ml, err_voxel_pct=100 * (v.voxel_ml - truth) / truth,
                               err_mesh_pct=100 * (v.mesh_ml - truth) / truth, seconds=m.seconds)
            if label == "midpoint threshold":
                masks[name] = mask
        out[name] = dict(truth_ml=truth, **rows)
    res["phantom_classical"] = out

    # windowing figure (phantom: ellipsoid only visible in a narrow window)
    k = seed_for(spec.sphere_center_mm, ph.spacing)[0]
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, name in zip(axs, ["Soft tissue", "Bone", "Brain"]):
        L, W = CT_PRESETS[name]
        show(ax, apply_window(ph.data[k], L, W), f"{name}: L={L}, W={W} HU")
    savefig(fig, "windowing_phantom.png")

    # phantom segmentation + meshes
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(2, 2, 1)
    show(ax, overlay(apply_window(ph.data[k], 40, 400), [(masks["sphere"][k], (230, 60, 60)), (masks["ellipsoid"][k], (60, 140, 255))], contour_only=True),
         "Region growing (axial)")
    ax = fig.add_subplot(2, 2, 2)
    sag = seed_for(spec.sphere_center_mm, ph.spacing)[1]
    show(ax, overlay(apply_window(ph.data[:, sag, :], 40, 400), [(masks["sphere"][:, sag, :], (230, 60, 60)), (masks["ellipsoid"][:, sag, :], (60, 140, 255))], contour_only=True),
         "Reformat: 2.5 mm steps", aspect=ph.spacing[0] / ph.spacing[2])
    ax = fig.add_subplot(2, 1, 2, projection="3d")
    render_mesh(ax, display_mesh(masks["sphere"] | masks["ellipsoid"], ph.spacing, 0.8), title="Marching-cubes meshes", elev=25)
    savefig(fig, "phantom_segmentation.png")

    # ---- MRA vertebrobasilar arteries
    mra = load_case(MRA["key"], MRA["factor"])
    s = MRA["seed"]
    sweep = []
    for lo in (1800, 2000, 2200, 2500):
        for conn in (6, 26):
            m = segment(mra.data, s, lo, MRA["hi"], conn, mra.spacing, Cleanup())
            v = compute_volumes(m, mra.spacing)
            sweep.append(dict(lo=lo, conn=conn, voxel_ml=v.voxel_ml, mesh_ml=v.mesh_ml))
    with measure() as mt:
        mmask = segment(mra.data, s, MRA["lo"], MRA["hi"], MRA["conn"], mra.spacing, Cleanup())
    mv = compute_volumes(mmask, mra.spacing)
    leak = segment(mra.data, s, 1800, MRA["hi"], 26, mra.spacing, Cleanup())
    leak_open = segment(mra.data, s, 1800, MRA["hi"], 26, mra.spacing, Cleanup(opening_mm=1.0))
    res["mra"] = dict(shape=mra.shape, spacing=mra.spacing, warnings=mra.warnings, seed=s, lo=MRA["lo"], conn=MRA["conn"],
                      voxel_ml=mv.voxel_ml, mesh_ml=mv.mesh_ml, seconds=mt.seconds, sweep=sweep,
                      leak_ml=compute_volumes(leak, mra.spacing).voxel_ml, leak_opened_ml=compute_volumes(leak_open, mra.spacing).voxel_ml)
    np.save(PROJECT_ROOT / "outputs" / "mra_classical.npy", mmask)
    L, W = auto_window(mra.data)
    mip = apply_window(mra.data.max(0), L, W)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.4))
    show(axs[0], overlay(mip, [(leak.any(0), (230, 60, 60))], contour_only=False, alpha=0.35), f"Threshold 1800: leak ({res['mra']['leak_ml']:.0f} ml)")
    show(axs[1], overlay(mip, [(leak_open.any(0), (230, 160, 60))], alpha=0.35), f"+ opening 1.0 mm ({res['mra']['leak_opened_ml']:.0f} ml)")
    show(axs[2], overlay(mip, [(mmask.any(0), (60, 200, 90))], alpha=0.5), f"Threshold 2000: vertebrobasilar arteries ({mv.voxel_ml:.2f} ml)")
    savefig(fig, "mra_threshold_leak.png")
    c6 = segment(mra.data, s, 2500, MRA["hi"], 6, mra.spacing, Cleanup())
    c26 = segment(mra.data, s, 2500, MRA["hi"], 26, mra.spacing, Cleanup())
    fig, axs = plt.subplots(1, 2, figsize=(8, 4.4))
    show(axs[0], overlay(mip, [(c6.any(0), (230, 60, 60))], alpha=0.6), f"6-connectivity: {compute_volumes(c6, mra.spacing).voxel_ml:.2f} ml")
    show(axs[1], overlay(mip, [(c26.any(0), (230, 60, 60))], alpha=0.6), f"26-connectivity: {compute_volumes(c26, mra.spacing).voxel_ml:.2f} ml")
    savefig(fig, "mra_connectivity.png")
    fig = plt.figure(figsize=(9, 5))
    ax = fig.add_subplot(1, 2, 1)
    show(ax, mip, "MRA subtraction, max-intensity projection")
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    render_mesh(ax, to_patient(display_mesh(mmask, mra.spacing, 0.7), mra.direction), color=(0.85, 0.25, 0.25), title="Vertebrobasilar mesh (patient axes)", elev=5, azim=-90)
    savefig(fig, "mra_mesh.png")

    # ---- ventricles
    t2 = load_case(VENT["key"], VENT["factor"], VENT["echo_min"])
    s = VENT["seed"]
    vmask = segment(t2.data, s, VENT["lo"], VENT["hi"], VENT["conn"], t2.spacing, Cleanup())
    vv = compute_volumes(vmask, t2.spacing)
    vleak = segment(t2.data, s, 450, VENT["hi"], 26, t2.spacing, Cleanup())
    vleak_o = segment(t2.data, s, 450, VENT["hi"], 26, t2.spacing, Cleanup(opening_mm=1.0))
    res["ventricles"] = dict(shape=t2.shape, spacing=t2.spacing, warnings=t2.warnings, seed=s, lo=VENT["lo"], conn=VENT["conn"],
                             voxel_ml=vv.voxel_ml, mesh_ml=vv.mesh_ml, leak26_ml=compute_volumes(vleak, t2.spacing).voxel_ml,
                             leak26_opened_ml=compute_volumes(vleak_o, t2.spacing).voxel_ml)
    np.save(PROJECT_ROOT / "outputs" / "vent_classical.npy", vmask)
    L, W = auto_window(t2.data)
    fig = plt.figure(figsize=(12, 4))
    for i, (m, t) in enumerate([(vleak, f"450, 26-conn: leak {res['ventricles']['leak26_ml']:.0f} ml"), (vmask, f"550, 6-conn: {vv.voxel_ml:.1f} ml")]):
        ax = fig.add_subplot(1, 3, i + 1)
        show(ax, overlay(apply_window(t2.data[s[0]], L, W), [(m[s[0]], (230, 60, 60))], alpha=0.45), t)
    ax = fig.add_subplot(1, 3, 3, projection="3d")
    render_mesh(ax, to_patient(display_mesh(vmask, t2.spacing, 0.8), t2.direction), color=(0.3, 0.55, 0.9), title="Ventricle mesh (4.4 mm slices)", elev=20, azim=-60)
    savefig(fig, "ventricles.png")


# ------------------------------------------------------------------ stage: sam2
def stage_sam2(res: dict) -> None:
    from recon3d.sam2_seg import sam2_propagate

    out = {}
    spec = PhantomSpec()
    ph = phantom()
    u8 = apply_window(ph.data, 40, 400)
    for name, c, hu, truth in [("sphere", spec.sphere_center_mm, spec.sphere_hu, spec.sphere_volume_ml),
                               ("ellipsoid", spec.ellipsoid_center_mm, spec.ellipsoid_hu, spec.ellipsoid_volume_ml)]:
        s = seed_for(c, ph.spacing)
        cl = segment(ph.data, s, (spec.background_hu + hu) / 2, 3000, 6, ph.spacing, Cleanup())
        r = sam2_propagate(u8, s)
        vs = compute_volumes(r.mask, ph.spacing)
        out[f"phantom_{name}"] = dict(truth_ml=truth, sam2_voxel_ml=vs.voxel_ml, sam2_mesh_ml=vs.mesh_ml,
                                      classical_voxel_ml=compute_volumes(cl, ph.spacing).voxel_ml, dice=dice(cl, r.mask),
                                      seconds=r.seconds, n_slices=ph.shape[0], device=r.device, peak_rss_mb=r.peak_rss_mb)
        if name == "ellipsoid":
            k = s[0]
            ph_fig = (apply_window(ph.data[k], 40, 400), cl[k], r.mask[k])
    for case, cfg, loader in [("mra", MRA, lambda: load_case(MRA["key"], MRA["factor"])),
                              ("ventricles", VENT, lambda: load_case(VENT["key"], VENT["factor"], VENT["echo_min"]))]:
        v = loader()
        cl = np.load(PROJECT_ROOT / "outputs" / f"{'mra' if case == 'mra' else 'vent'}_classical.npy")
        z0, z1 = cfg["sam2_range"]
        L, W = auto_window(v.data)
        r = sam2_propagate(apply_window(v.data, L, W), cfg["seed"], z_range=(z0, z1))
        cin = np.zeros_like(cl)
        cin[z0:z1 + 1] = cl[z0:z1 + 1]
        out[case] = dict(dice=dice(cin, r.mask), dice_seed_slice=dice(cl[cfg["seed"][0]], r.seed_slice_mask),
                         sam2_voxel_ml=compute_volumes(r.mask, v.spacing).voxel_ml, classical_voxel_ml=compute_volumes(cin, v.spacing).voxel_ml,
                         seconds=r.seconds, n_slices=z1 - z0 + 1, device=r.device, peak_rss_mb=r.peak_rss_mb,
                         per_slice=[None if np.isnan(x) else float(x) for x in per_slice_dice(cin[z0:z1 + 1], r.mask[z0:z1 + 1])])
        np.save(PROJECT_ROOT / "outputs" / f"sam2_{case}.npy", r.mask)
        k = cfg["seed"][0]
        if case == "mra":
            mra_fig = (apply_window(v.data.max(0), L, W), cin.any(0), r.mask.any(0))
        else:
            vent_fig = (apply_window(v.data[k], L, W), cl[k], r.mask[k])
    res["sam2"] = out
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (img, a, b), t in zip(axs, [ph_fig, mra_fig, vent_fig], [
        f"Phantom ellipsoid - Dice {out['phantom_ellipsoid']['dice']:.3f}",
        f"MRA vertebrobasilar (projection) - Dice {out['mra']['dice']:.2f}",
        f"Ventricles - Dice 3D {out['ventricles']['dice']:.2f}, seed slice {out['ventricles']['dice_seed_slice']:.2f}",
    ]):
        show(ax, overlay(img, [(a, (230, 60, 60)), (b, (60, 140, 255))], contour_only=True), t)
    fig.suptitle("Red = classical region growing, blue = SAM2-tiny (one click, propagated)", fontsize=10)
    savefig(fig, "sam2_comparison.png")
    fig, ax = plt.subplots(figsize=(8, 3))
    for case, col in [("mra", "#d9534f"), ("ventricles", "#3b82f6")]:
        z0 = (MRA if case == "mra" else VENT)["sam2_range"][0]
        ps = out[case]["per_slice"]
        ax.plot([z0 + i for i in range(len(ps))], [np.nan if x is None else x for x in ps], "o-", color=col, label=case, ms=3)
    ax.set_xlabel("native slice")
    ax.set_ylabel("Dice")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Per-slice agreement SAM2 vs classical: propagation drifts away from the prompt slice")
    savefig(fig, "sam2_per_slice.png")


# ------------------------------------------------------------------ stage: llm
def stage_llm(res: dict) -> None:
    from recon3d.llm.assistant import review_segmentation
    from recon3d.llm.backends import all_backends

    out = res.get("llm", {})
    t2 = load_case(VENT["key"], VENT["factor"], VENT["echo_min"])
    s = VENT["seed"]
    L, W = auto_window(t2.data)
    for b in all_backends():
        ok, why = b.available()
        if not ok:
            out[b.name] = dict(available=False, reason=why)
            continue
        # start from the leaking segmentation to test whether the assistant notices it
        leak = segment(t2.data, s, 450, VENT["hi"], 26, t2.spacing, Cleanup())
        v = compute_volumes(leak, t2.spacing)
        with measure() as m:
            r, imgs = review_segmentation(b, t2.data, leak, t2.spacing, t2.units, t2.modality, t2.metadata.get("BodyPartExamined", ""),
                                          L, W, (450, VENT["hi"]), {"voxel": v.voxel_ml, "mesh": v.mesh_ml}, "lateral ventricles (CSF)",
                                          seed_value=float(t2.data[s]))
        entry = dict(available=True, model=b.model, seconds=m.seconds, retried=r.retried, error=r.error,
                     tokens_in=r.replies[-1].input_tokens if r.replies else None, tokens_out=r.replies[-1].output_tokens if r.replies else None,
                     answer=r.parsed.model_dump() if r.parsed else None, raw=r.replies[-1].text[:4000] if r.replies else None)
        a = r.parsed or r.unchecked
        if a is not None:
            from recon3d.llm.assistant import audit_assessment, automatic_checks
            from recon3d.segmentation import suggest_range

            flags = automatic_checks(t2.data, leak, t2.spacing)
            fb = suggest_range(t2.data, s, t2.spacing)
            au = audit_assessment(a, v.voxel_ml, float(t2.data[s]), flags, (float(fb[0]), float(fb[1])))
            entry.update(answer=a.model_dump(), auto_checks=flags, audit_flags=au.flags, effective_plausibility=au.effective_plausibility,
                         applied_range=au.safe_range, range_source=au.range_source)
            fixed = segment(t2.data, s, au.safe_range[0], au.safe_range[1], 26, t2.spacing, Cleanup())
            entry["before_ml"] = v.voxel_ml
            entry["after_apply_voxel_ml"] = compute_volumes(fixed, t2.spacing).voxel_ml
        out[b.name] = entry
        (FIG / f"llm_input_{b.name}.png").write_bytes(imgs[0])
        print(b.name, json.dumps(entry, default=float)[:600])
    res["llm"] = out


# ------------------------------------------------------------------ stage: part b
def stage_partb(res: dict) -> None:
    import trimesh

    from recon3d.llm.assistant import plan_reconstruction
    from recon3d.llm.backends import make_backend
    from recon3d.reconstruct import apply_plan, otsu_plan, scale_generated_mesh
    from recon3d.segmentation import region_grow
    from recon3d.triposr_runner import composite_on_grey, prepare_rgba, run_triposr

    out = {}
    mra = load_case(MRA["key"], MRA["factor"])
    L, W = auto_window(mra.data)
    b = make_backend()
    ok, why = b.available()
    plan, plan_src, plan_sec = None, "otsu", None
    if ok:
        t0 = time.perf_counter()
        r, _ = plan_reconstruction(b, mra.data, mra.spacing, mra.units, mra.modality, mra.metadata.get("BodyPartExamined", ""), L, W, mra.shape[0])
        plan_sec = time.perf_counter() - t0
        rejected, flags = None, []
        if r.parsed:
            from recon3d.llm.assistant import audit_plan

            flags = audit_plan(r.parsed, mra.data)
            if flags:
                rejected = r.parsed
            else:
                plan, plan_src = r.parsed, f"{b.name}:{b.model}"
        out["auto_mra_llm"] = dict(raw_plan=r.parsed.model_dump() if r.parsed else None, error=r.error, guardrail_flags=flags,
                                   rejected=rejected is not None)
        if rejected is not None:
            rej = apply_plan(mra.data, mra.spacing, rejected)
            out["auto_mra_llm"]["rejected_voxel_ml"] = rej.voxel_ml
    if plan is None:
        plan = otsu_plan(mra.data)
        if out.get("auto_mra_llm", {}).get("rejected"):
            plan_src = "otsu (LLM plan rejected by guardrail)"
    rec = apply_plan(mra.data, mra.spacing, plan)
    ot = apply_plan(mra.data, mra.spacing, otsu_plan(mra.data))
    out["auto_mra"] = dict(plan=plan.model_dump(), plan_source=plan_src, plan_seconds=plan_sec, voxel_ml=rec.voxel_ml, mesh_ml=rec.mesh_ml,
                           otsu_lower=otsu_plan(mra.data).threshold_lower, otsu_voxel_ml=ot.voxel_ml, llm_unavailable_reason=None if ok else why)
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    if out.get("auto_mra_llm", {}).get("rejected"):
        rp = out["auto_mra_llm"]["raw_plan"]
        render_mesh(ax, to_patient(rej.mesh, mra.direction), (0.9, 0.35, 0.2),
                    f"LLM plan [{rp['threshold_lower']:.0f}, {rp['threshold_upper']:.0f}]: {rej.voxel_ml:.0f} ml\nREJECTED by guardrail", 5, -90, max_faces=15000)
    else:
        render_mesh(ax, to_patient(rec.mesh, mra.direction), (0.9, 0.35, 0.2), f"LLM plan [{plan.threshold_lower:.0f}, {plan.threshold_upper:.0f}]: {rec.voxel_ml:.0f} ml", 5, -90)
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    render_mesh(ax, to_patient(ot.mesh, mra.direction), (0.6, 0.6, 0.6), f"Otsu [{otsu_plan(mra.data).threshold_lower:.0f}, max]: {ot.voxel_ml:.0f} ml", 5, -90)
    savefig(fig, "partb_auto_mra.png")

    # single slice -> TripoSR, phantom ellipsoid and real ventricles
    spec = PhantomSpec()
    ph = phantom()
    t2 = load_case(VENT["key"], VENT["factor"], VENT["echo_min"])
    cases = [
        ("phantom_ellipsoid", ph, seed_for(spec.ellipsoid_center_mm, ph.spacing), (spec.background_hu + spec.ellipsoid_hu) / 2, 3000, (40, 400), spec.ellipsoid_volume_ml),
        ("ventricles", t2, VENT["seed"], VENT["lo"], VENT["hi"], auto_window(t2.data), None),
    ]
    fig = plt.figure(figsize=(12, 7.5))
    for row, (name, v, s, lo, hi, (wl, ww), truth) in enumerate(cases):
        m2 = region_grow(v.data[s[0]], s[1:], lo, hi, 4)
        img = composite_on_grey(prepare_rgba(apply_window(v.data[s[0]], wl, ww), m2, v.spacing[1] / v.spacing[2]))
        r = run_triposr(img, tag=name)
        gen, scale = scale_generated_mesh(trimesh.load(r["mesh"], force="mesh"), m2, v.spacing[1:])
        gt_mask = segment(v.data, s, lo, hi, 6, v.spacing, Cleanup())
        gt = compute_volumes(gt_mask, v.spacing)
        gen_ml = abs(gen.volume) / 1000
        out[f"triposr_{name}"] = dict(generated_ml=gen_ml, ground_truth_ml=gt.voxel_ml, analytic_ml=truth, error_pct=100 * (gen_ml - gt.voxel_ml) / gt.voxel_ml,
                                      seconds=r["seconds_total"], peak_rss_mb_child=r["peak_rss_mb"], device=r["device_used"], faces=r["faces"])
        ax = fig.add_subplot(2, 3, 3 * row + 1)
        show(ax, np.asarray(img), f"{name}: input (1 slice)")
        ax = fig.add_subplot(2, 3, 3 * row + 2, projection="3d")
        render_mesh(ax, gen, (0.55, 0.3, 0.7), f"TripoSR: {gen_ml:.1f} ml", 20, -60)
        ax = fig.add_subplot(2, 3, 3 * row + 3, projection="3d")
        render_mesh(ax, to_patient(display_mesh(gt_mask, v.spacing, 0.8), v.direction), (0.2, 0.5, 0.85), f"All slices: {gt.voxel_ml:.1f} ml", 20, -60)
    savefig(fig, "partb_triposr_vs_truth.png")
    res["partb"] = out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="classical,sam2,llm,partb")
    args = ap.parse_args()
    res = load_results()
    for st in args.stages.split(","):
        t0 = time.perf_counter()
        {"classical": stage_classical, "sam2": stage_sam2, "llm": stage_llm, "partb": stage_partb}[st](res)
        res.setdefault("timing_s", {})[st] = time.perf_counter() - t0
        res["peak_rss_mb_figure_script"] = peak_rss_mb()
        save_results(res)
    print(json.dumps({k: v for k, v in res.items() if k != "llm"}, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
