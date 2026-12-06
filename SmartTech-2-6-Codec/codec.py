"""Differential video codec with adaptive I/D/P frames and block motion compensation.

Frame types
  I  intra frame     : raw pixels (first frame, scene cuts)
  D  delta frame     : thresholded pixel difference to the previous reconstructed frame
  P  predicted frame : block motion vectors + thresholded residual after motion compensation

Frame-type decision (per frame, against the reconstructed previous frame)
  1. Motion statistics of the difference frame d = cur - prev:
       MAD       = mean |d|                       (how much changes)
       roughness = mean |grad d| / mean |d|       (smoothness: ~1.4 for white sensor noise,
                                                   << 1 for spatially coherent motion)
  2. MAD < MAD_D and noise-like difference  -> only a D frame is considered (no search needed)
  3. otherwise motion estimation is run and the candidates (D if MAD is low, P, I) are compared
     by their real packet size; the smallest wins. A scene cut makes the P residual so large
     that the raw I frame is cheaper, so cuts are detected without a hand-tuned "MAD_I" limit.

encode() produces real byte packets, decode() rebuilds the video from those packets only.
"""

import argparse
import struct
import zlib

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from numpy.lib.stride_tricks import sliding_window_view

W, H = 160, 128          # working resolution
B, R = 16, 16            # block size, search range (+-R pixels)
T = 10                   # pixel-difference threshold
MAD_D = 3.0              # below this mean |difference| the frame is (nearly) static
S_NOISE = 1.0            # roughness above this -> difference looks like noise, not motion
SWEEP_T = (0, 2, 5, 10, 15, 20, 30, 40)
STUDY_B, STUDY_R = (8, 16), (4, 8, 16)
COL = {"I": "red", "P": "green", "D": "blue"}

# input 
def video_info(path):
    cap = cv2.VideoCapture(path)
    info = dict(frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), fps=float(cap.get(cv2.CAP_PROP_FPS)),
                size=(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
    cap.release()
    return info

def load_video(path, n=30):
    """Read up to n frames (n=None: the whole video) as grayscale, resized to W x H."""
    cap, frames = cv2.VideoCapture(path), []
    while n is None or len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        frames.append(cv2.resize(g, (W, H)).astype(np.int16))
    cap.release()
    if len(frames) < 2:
        raise ValueError(f"could not read at least 2 frames from {path}")
    return frames

def synthetic(n=30, cut=20, speed=1):
    """Panning textured background + moving square + sensor noise, pause at t=8..12, cut at t=cut."""
    rng = np.random.default_rng(0)
    tex_w = max(400, W + 2 * speed * n + 8)          # wide enough for any n

    def tex():
        t = cv2.GaussianBlur(rng.random((H, tex_w)).astype(np.float32), (0, 0), 3)
        return cv2.normalize(t, None, 0, 200, cv2.NORM_MINMAX)

    bg1, bg2 = tex(), tex()
    frames = []
    for t in range(n):
        s = t if t < 8 else (8 if t < 13 else t - 5)
        px, ox = 2 * s * speed, 10 + 3 * s * speed
        f = (bg1 if t < cut else bg2)[:, px:px + W].copy()
        cv2.rectangle(f, (ox, 50), (ox + 30, 80), 255, -1)
        f += rng.normal(0, 2, f.shape)
        frames.append(np.clip(f, 0, 255).astype(np.int16))
    return frames

# core: differencing, statistics 
def thresh(res, t=T):
    """Keep only differences larger than t."""
    return np.where(np.abs(res) > t, res, 0).astype(np.int16)


def motion_stats(cur, prev):
    """Return (MAD, roughness) of the difference frame."""
    d = (cur - prev).astype(np.float32)
    mad = float(np.abs(d).mean())
    if mad < 1e-6:
        return mad, np.inf
    grad = 0.5 * (np.abs(np.diff(d, axis=0)).mean() + np.abs(np.diff(d, axis=1)).mean())
    return mad, float(grad / mad)


# core: block motion estimation / compensation 
def motion_estimate(prev, cur, b=B, r=R):
    """Full-search block matching (SAD). Returns one (dy, dx) per block.
    The block at (y, x) of cur is best matched by prev[y+dy : y+dy+b, x+dx : x+dx+b].
    The zero vector wins ties."""
    h, w = cur.shape
    mv = np.zeros((h // b, w // b, 2), np.int16)
    for by in range(0, h, b):
        for bx in range(0, w, b):
            blk = cur[by:by + b, bx:bx + b]
            y0, y1 = max(by - r, 0), min(by + b + r, h)
            x0, x1 = max(bx - r, 0), min(bx + b + r, w)
            win = sliding_window_view(prev[y0:y1, x0:x1], (b, b)) # every candidate position
            sad = np.abs(win - blk).sum(axis=(2, 3))
            iy, ix = np.unravel_index(np.argmin(sad), sad.shape)
            if sad[iy, ix] < sad[by - y0, bx - x0]:
                mv[by // b, bx // b] = (y0 + iy - by, x0 + ix - bx)
    return mv

def compensate(prev, mv, b=B):
    """Build the predicted frame by shifting blocks of prev according to mv."""
    pred = np.empty_like(prev)
    for i in range(mv.shape[0]):
        for j in range(mv.shape[1]):
            dy, dx = int(mv[i, j, 0]), int(mv[i, j, 1])
            y, x = i * b + dy, j * b + dx
            pred[i * b:(i + 1) * b, j * b:(j + 1) * b] = prev[y:y + b, x:x + b]
    return pred

# bitstream
def idx_dtype(shape):
    return "<u2" if shape[0] * shape[1] < 65536 else "<u4"

def pack_res(res):
    idx = np.flatnonzero(res)
    return (struct.pack("<I", idx.size) + idx.astype(idx_dtype(res.shape)).tobytes()
            + res.ravel()[idx].astype("<i2").tobytes())

def unpack_res(buf, pos, shape):
    n, = struct.unpack_from("<I", buf, pos)
    pos += 4
    dt = np.dtype(idx_dtype(shape))
    idx = np.frombuffer(buf, dt, n, pos)
    pos += n * dt.itemsize
    val = np.frombuffer(buf, "<i2", n, pos)
    res = np.zeros(shape[0] * shape[1], np.int16)
    res[idx] = val
    return res.reshape(shape), pos + 2 * n

def pack_I(cur):
    return b"I" + cur.astype(np.uint8).tobytes()

def pack_D(res):
    return b"D" + pack_res(res)

def pack_P(mv, res):
    return b"P" + mv.astype(np.int8).tobytes() + pack_res(res)

def encode(frames, t=T, b=B, r=R, mad_d=MAD_D, s_noise=S_NOISE, progress=None):
    """Adaptive I/D/P encoder. Predicts from the *reconstructed* previous frame (closed loop).
    progress(done, total) is called after every frame if given.
    Returns (info, recon, packets)."""
    shape = frames[0].shape
    assert shape[0] % b == 0 and shape[1] % b == 0, "frame size must be a multiple of the block size"
    assert r <= 127, "motion vectors are stored as int8"
    packets = [pack_I(frames[0])]
    recon = [frames[0].copy()]
    info = [dict(type="I", mad=0.0, rough=np.nan, bytes=len(packets[0]), mv=None)]
    for k, cur in enumerate(frames[1:], 1):
        prev = recon[-1]
        mad, rough = motion_stats(cur, prev)
        cands = {}                                     # type -> (packet, reconstruction, mv)
        if mad < mad_d:
            res = thresh(cur - prev, t)
            cands["D"] = (pack_D(res), np.clip(prev + res, 0, 255), None)
        if not (mad < mad_d and rough > s_noise):      # noise-only differences need no search
            mv = motion_estimate(prev, cur, b, r)
            pred = compensate(prev, mv, b)
            res = thresh(cur - pred, t)
            cands["P"] = (pack_P(mv, res), np.clip(pred + res, 0, 255), mv)
            cands["I"] = (pack_I(cur), cur.copy(), None)
        kind = min(cands, key=lambda c: len(cands[c][0]))
        pkt, rec, mv = cands[kind]
        packets.append(pkt)
        recon.append(rec.astype(np.int16))
        info.append(dict(type=kind, mad=mad, rough=rough, bytes=len(pkt), mv=mv))
        if progress:
            progress(k, len(frames) - 1)
    return info, recon, packets

def decode(packets, shape, b=B):
    """Rebuild the video from the byte packets alone."""
    h, w = shape
    out = []
    for p in packets:
        kind = chr(p[0])
        if kind == "I":
            f = np.frombuffer(p, np.uint8, h * w, 1).reshape(h, w).astype(np.int16)
        else:
            pos = 1
            if kind == "P":
                nb = (h // b) * (w // b) * 2
                mv = np.frombuffer(p, np.int8, nb, 1).reshape(h // b, w // b, 2).astype(int)
                pos += nb
                pred = compensate(out[-1], mv, b)
            else:
                pred = out[-1]
            res, pos = unpack_res(p, pos, shape)
            f = np.clip(pred + res, 0, 255)
        out.append(f.astype(np.int16))
    return out

# evaluation 
def psnr(a, b):
    mse = ((a.astype(np.float64) - b) ** 2).mean()
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)

def summarize(frames, recon, packets):
    raw = frames[0].size * len(frames)
    size = sum(len(p) for p in packets)
    zsize = sum(len(zlib.compress(p, 9)) for p in packets)
    return dict(ratio=raw / size, ratio_z=raw / zsize,
                psnr=float(np.mean([psnr(a, b) for a, b in zip(frames, recon)])))

def study_data(frames, t, mad_d=MAD_D, s_noise=S_NOISE, progress=None):
    """Compression / quality for several block sizes and search ranges."""
    out, done, total = {}, 0, len(STUDY_B) * len(STUDY_R)
    for b in STUDY_B:
        out[b] = []
        for r in STUDY_R:
            _, rec, pk = encode(frames, t, b, r, mad_d, s_noise)
            out[b].append(summarize(frames, rec, pk))
            done += 1
            if progress:
                progress("Block size / search range study", done / total)
    return out

def analyze(frames, t=T, b=B, r=R, mad_d=MAD_D, s_noise=S_NOISE, sweep=True,
            study_frames=None, progress=None):
    """Run the whole pipeline once and return everything the CLI and the GUI show.
    progress(label, fraction) is optional."""
    shape = frames[0].shape
    enc_progress = (lambda k, n: progress("Encoding", k / n)) if progress else None
    info, recon, packets = encode(frames, t, b, r, mad_d, s_noise, progress=enc_progress)
    dec = decode(packets, shape, b)
    res = dict(
        params=dict(t=t, b=b, r=r, mad_d=mad_d, s_noise=s_noise),
        info=info, recon=recon, packets=packets, dec=dec,
        ok=all(np.array_equal(x, y) for x, y in zip(dec, recon)),
        summary=summarize(frames, recon, packets),
        psnrs=[psnr(x, y) for x, y in zip(frames, dec)],
        bytes=sum(len(p) for p in packets), raw=frames[0].size * len(frames),
        sweep=None, study=None)
    if sweep:
        res["sweep"] = []
        ts = sorted(set(SWEEP_T) | {t})
        for i, tt in enumerate(ts):
            if tt == t:
                q = res["summary"]
            else:
                _, rec, pk = encode(frames, tt, b, r, mad_d, s_noise)
                q = summarize(frames, rec, pk)
            res["sweep"].append((tt, q["ratio"], q["psnr"]))
            if progress:
                progress("Threshold sweep", (i + 1) / len(ts))
    if study_frames is not None:
        res["study"] = study_data(study_frames, t, mad_d, s_noise, progress)
    return res

# figures
def legend_types(ax):
    ax.legend(handles=[Patch(color=c, label=f"{k} frame") for k, c in COL.items()], fontsize=8)

def fig_pair(frames, recon, info, t, b, r, i=None):
    """Step-by-step view of frame i against the reconstructed frame i-1 (default: first P frame)."""
    if i is None:
        i = next((k for k, x in enumerate(info) if x["type"] == "P"), None)
        if i is None:
            return None
    prev, cur, mv = recon[i - 1], frames[i], info[i]["mv"]
    if mv is None:                          # I or D frame: estimate vectors just for illustration
        mv = motion_estimate(prev, cur, b, r)
    pred = compensate(prev, mv, b)
    diff, res = np.abs(cur - prev), np.abs(cur - pred)
    panels = [
        ("previous frame (reconstructed)", prev, 255), ("current frame", cur, 255),
        ("|difference|", diff, 64), (f"difference > {t} (stored in D frame)", np.where(diff > t, 255, 0), 255),
        ("motion vectors (arrows = object motion)", cur, 255), ("motion-compensated frame", pred, 255),
        ("|cur - compensated|", res, 64), (f"residual > {t} (stored in P frame)", np.where(res > t, 255, 0), 255),
    ]
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    for a, (title, img, vmax) in zip(ax.ravel(), panels):
        a.imshow(img, cmap="gray", vmin=0, vmax=vmax)
        a.set_title(title, fontsize=10)
        a.axis("off")
    for k in range(0, cur.shape[1] + 1, b):
        ax[1, 0].axvline(k - 0.5, lw=0.3, c="cyan")
    for k in range(0, cur.shape[0] + 1, b):
        ax[1, 0].axhline(k - 0.5, lw=0.3, c="cyan")
    ys, xs = np.mgrid[0:mv.shape[0], 0:mv.shape[1]]
    # mv points to where the block came from in prev, so the object moved by -mv
    ax[1, 0].quiver(xs * b + b / 2, ys * b + b / 2, -mv[..., 1], -mv[..., 0],
                    color="red", angles="xy", scale_units="xy", scale=1)
    fig.suptitle(f"Frames {i - 1} -> {i} (coded as {info[i]['type']}): changed pixels without motion "
                 f"compensation {np.count_nonzero(diff > t)}, with {np.count_nonzero(res > t)}")
    fig.tight_layout()
    return fig

def fig_stats(info, sweep, t):
    ncols = 3 if sweep else 2
    fig, ax = plt.subplots(1, ncols, figsize=(6 * ncols, 4.8))
    ks = np.arange(1, len(info))
    for a, key, label in ((ax[0], "mad", "MAD = mean |cur - prev|"),
                          (ax[1], "rough", "roughness = mean|grad d| / mean|d|")):
        vals = [info[k][key] for k in ks]
        vals = [v if np.isfinite(v) else np.nan for v in vals]
        a.plot(ks, vals, "k-", lw=0.8)
        a.scatter(ks, vals, c=[COL[info[k]["type"]] for k in ks], zorder=3)
        a.set(xlabel="frame", ylabel=label)
        legend_types(a)
    ax[0].axhline(MAD_D, ls="--", c="blue")
    ax[0].set_title(f"Motion statistic 1: MAD (dashed: default MAD_D={MAD_D})")
    ax[1].axhline(S_NOISE, ls="--", c="gray")
    ax[1].axhline(np.sqrt(2), ls=":", c="gray")
    ax[1].set_title(f"Statistic 2: smoothness of difference (dotted: sqrt2 = white noise)")
    if sweep:
        ax[2].plot([s[1] for s in sweep], [s[2] for s in sweep], "o-")
        for tt, c, q in sweep:
            ax[2].annotate(f"T={tt}", (c, q), textcoords="offset points", xytext=(4, 4))
        cur = next(s for s in sweep if s[0] == t)
        ax[2].scatter([cur[1]], [cur[2]], s=120, facecolors="none", edgecolors="red", zorder=4)
        ax[2].set(title="Threshold trade-off (red ring = chosen T)", xlabel="compression ratio",
                  ylabel="mean PSNR (dB)")
    fig.tight_layout()
    return fig

def fig_sizes(info, psnrs, h, w):
    n = len(info)
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    ax[0].bar(range(n), [r["bytes"] for r in info], color=[COL[r["type"]] for r in info])
    ax[0].axhline(h * w, ls="--", c="k")
    ax[0].text(n - 1, h * w * 1.1, "raw frame size", ha="right", fontsize=8)
    ax[0].set(yscale="log", ylabel="bytes per frame", title="Encoded size per frame")
    legend_types(ax[0])
    ax[1].plot([p if p < 99 else np.nan for p in psnrs], "ko-", ms=3)
    ax[1].set(xlabel="frame", ylabel="PSNR (dB)", title="Quality per frame (lossless I frames not shown)")
    fig.tight_layout()
    return fig

def fig_recon(frames, dec, info, t, ks=None):
    """Original / decoded / error for the frames in ks (default: one example of each type)."""
    if ks is None:
        picks = {}
        for k, x in enumerate(info):
            if k > 0:
                picks.setdefault(x["type"], k)
        picks.setdefault("I", 0)
        ks = [picks[kind] for kind in "IDP" if kind in picks]
    fig, ax = plt.subplots(len(ks), 3, figsize=(10, 3.2 * len(ks)), squeeze=False)
    for row, k in enumerate(ks):
        err = np.abs(frames[k] - dec[k])
        items = [(f"original, frame {k} ({info[k]['type']})", frames[k], 255),
                 ("decoded from bitstream", dec[k], 255),
                 (f"|error| (max {err.max()}, shown 0..{max(t, 1)})", err, max(t, 1))]
        for a, (title, img, vmax) in zip(ax[row], items):
            a.imshow(img, cmap="gray", vmin=0, vmax=vmax)
            a.set_title(title, fontsize=9)
            a.axis("off")
    fig.tight_layout()
    return fig

def fig_params(study):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for b, rows in study.items():
        ax[0].plot(STUDY_R, [s["ratio"] for s in rows], "o-", label=f"B={b}")
        ax[1].plot(STUDY_R, [s["psnr"] for s in rows], "o-", label=f"B={b}")
    ax[0].set(xlabel="search range R (pixels)", ylabel="compression ratio", title="Compression vs search range")
    ax[1].set(xlabel="search range R (pixels)", ylabel="mean PSNR (dB)", title="Quality vs search range")
    for a in ax:
        a.set_xticks(STUDY_R)
        a.legend()
    fig.tight_layout()
    return fig

def study_rows(study):
    return [dict(**{"block size": b, "search range": r, "compression ratio": round(s["ratio"], 2),
                    "mean PSNR (dB)": round(s["psnr"], 1)})
            for b, rows in study.items() for r, s in zip(STUDY_R, rows)]

# command line
def save(fig, path):
    if fig is None:
        print(f"no figure for {path} (no suitable frame in this clip)")
        return
    fig.savefig(path, dpi=100)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", help="video file (default: synthetic clip)")
    ap.add_argument("-n", type=int, default=30, help="number of frames to use")
    a = ap.parse_args()
    try:
        frames = load_video(a.video, a.n) if a.video else synthetic(a.n)
    except ValueError as e:
        raise SystemExit(str(e))
    study = frames if a.video else synthetic(a.n, speed=2) # faster motion makes R matter
    res = analyze(frames, study_frames=study)
    info, s = res["info"], res["summary"]

    print(f"frame types: {''.join(r['type'] for r in info)}")
    print(f"decoder output identical to encoder reconstruction: {res['ok']}")
    print(f"T={T}, B={B}, R={R}: measured size {res['bytes']} bytes of {res['raw']} raw -> "
          f"ratio {s['ratio']:.1f}:1 ({s['ratio_z']:.1f}:1 with zlib on top), mean PSNR {s['psnr']:.1f} dB")
    for tt, c, q in res["sweep"]:
        print(f"threshold {tt:>2}: ratio {c:5.1f}:1, PSNR {q:5.1f} dB")
    print("block size / search range study:")
    for row in study_rows(res["study"]):
        print(f"  B={row['block size']:>2} R={row['search range']:>2}: "
              f"ratio {row['compression ratio']:5.2f}:1, PSNR {row['mean PSNR (dB)']:5.1f} dB")

    save(fig_pair(frames, res["recon"], info, T, B, R), "fig1_frame_pair.png")
    save(fig_stats(info, res["sweep"], T), "fig2_statistics.png")
    save(fig_sizes(info, res["psnrs"], *frames[0].shape), "fig3_frame_sizes.png")
    save(fig_recon(frames, res["dec"], info, T), "fig4_reconstruction.png")
    save(fig_params(res["study"]), "fig5_parameter_study.png")

if __name__ == "__main__":
    main()
