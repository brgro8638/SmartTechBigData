"""Streamlit frontend for the motion-estimation codec. Run with: streamlit run app.py"""

import hashlib
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

import codec

SAMPLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample.mp4")

TYPE_COLORS = {"I": "#257de0", "P": "#f47230", "D": "#00b894"}
TYPE_NAMES = {"I": "I-frame (too much motion)", "P": "P-frame (block matching)", "D": "D-frame (plain difference)"}
BAR_COLOR = "#257de0"
GRID = "#e5e5e5"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": "#444444",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                     "axes.spines.right": False})


@st.cache_data
def load(path, max_frames):
    return codec.read_video(path, max_frames)


@st.cache_data
def run_codec(path, max_frames, low, high, method, block, search, pixel_threshold, q):
    return codec.encode_video(load(path, max_frames), low, high, method, block, search, pixel_threshold, q)


@st.cache_data
def run_comparison(path, max_frames, indices, block, search):
    return codec.compare_methods(load(path, max_frames), indices, block, search)


@st.cache_data
def motion_for_frame(path, max_frames, t, method, block, search):
    frames = load(path, max_frames)
    vectors, points = codec.estimate_motion(frames[t], frames[t - 1], method, block, search)
    return vectors, points, codec.compensate(frames[t - 1], vectors, block)


def video_path(upload):
    """Return a file path for the chosen video (uploads are stored under a content hash so caching works)."""
    if upload is None:
        return SAMPLE_PATH
    data = upload.getvalue()
    path = os.path.join(tempfile.gettempdir(), hashlib.md5(data).hexdigest() + ".mp4")
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(data)
    return path


def per_frame_chart(df, column, ylabel, low=None, high=None):
    """Values per frame coloured by frame type, with optional threshold lines."""
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.plot(df["frame"], df[column], color="#bbbbbb", linewidth=1, zorder=1)
    for ftype, color in TYPE_COLORS.items():
        part = df[df["type"] == ftype]
        ax.scatter(part["frame"], part[column], s=22, color=color, edgecolor="white", linewidth=0.8,
                   label=TYPE_NAMES[ftype], zorder=2)
    for value, name in [(low, "low threshold"), (high, "high threshold")]:
        if value is not None:
            ax.axhline(value, color="#666666", linestyle="--", linewidth=1)
            ax.text(df["frame"].max(), value, f" {name}", va="bottom", ha="right", color="#444444")
    ax.set_xlabel("Frame")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3, frameon=False)
    return fig


def bar_chart(ax, labels, values, title, fmt):
    """Single-measure horizontal bar chart with value labels."""
    ax.barh(labels, values, color=BAR_COLOR, height=0.6)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for i, v in enumerate(values):
        ax.text(v, i, " " + fmt.format(v), va="center", color="#333333")
    ax.set_xlim(0, max(values) * 1.25)


def show_image(ax, img, title, cmap="gray", vmax=255):
    ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


st.set_page_config(page_title="Motion Estimation Codec", layout="wide")
st.title("Motion estimation video codec")
st.caption("Each frame is compared with the previous one. The share of changed pixels decides whether the frame "
           "is coded as a plain difference (D), with block-matching motion estimation (P) or on its own (I).")

with st.sidebar:
    st.header("Video")
    upload = st.file_uploader("Upload a video (optional)", type=["mp4", "avi", "mov"])
    max_frames = st.slider("Max frames", 10, 200, 80, 10)
    st.header("Frame type decision")
    pixel_threshold = st.slider("Pixel change threshold", 1, 60, 15,
                                help="A pixel counts as changed when |difference| is above this value.")
    low = st.slider("Low motion threshold (% changed pixels)", 0.0, 20.0, 2.0, 0.5)
    high = st.slider("High motion threshold (% changed pixels)", 10.0, 100.0, 40.0, 5.0)
    st.header("Motion estimation")
    method = st.selectbox("Method used by the codec", list(codec.METHODS), index=2)
    block = st.selectbox("Block size", [16, 8])
    search = st.slider("Search range (± pixels)", 2, 15, 7)
    q = st.slider("Quantisation step", 1, 32, 8, help="Larger step = fewer bits, lower quality.")

path = video_path(upload)
if not os.path.exists(path):
    st.error("sample.mp4 not found. Run `python make_sample_video.py` first or upload a video.")
    st.stop()

frames = load(path, max_frames)
if len(frames) < 2:
    st.error("Could not read at least two frames from the video.")
    st.stop()

with st.spinner("Encoding video..."):
    df, recon, vectors_by_frame = run_codec(path, max_frames, low / 100, high / 100, method, block, search,
                                            pixel_threshold, q)

view = st.radio("View", ["Codec overview", "Frame inspector", "ME method comparison"], horizontal=True,
                label_visibility="collapsed")
counts = df["type"].value_counts()

if view == "Codec overview":
    bpp = df["bits per pixel"].mean()
    cols = st.columns(3)
    cols[0].metric("Frames", len(df))
    cols[1].metric("Compression vs raw 8 bpp", f"{8 / bpp:.1f}x")
    cols[2].metric("Mean PSNR", f"{df['PSNR (dB)'].mean():.1f} dB")
    cols = st.columns(3)
    cols[0].metric("I-frames", int(counts.get("I", 0)))
    cols[1].metric("P-frames", int(counts.get("P", 0)))
    cols[2].metric("D-frames", int(counts.get("D", 0)))

    st.subheader("Motion per frame (% of pixels changed)")
    st.pyplot(per_frame_chart(df, "motion %", "% changed pixels", low, high))
    st.subheader("Estimated size per frame (bits per pixel)")
    st.pyplot(per_frame_chart(df, "bits per pixel", "bits per pixel"))
    st.caption("Size is the entropy of the quantised residual (+ motion vectors for P-frames), i.e. what an ideal "
               "entropy coder would need.")
    with st.expander("Per-frame table"):
        st.dataframe(df.round(2), hide_index=True)

elif view == "Frame inspector":
    t = st.slider("Frame", 1, len(frames) - 1, int(df.index[df["type"] == "P"][0]) if "P" in counts else 1)
    row = df.iloc[t]
    st.markdown(f"**Frame {t}** – {TYPE_NAMES[row['type']]}, {row['motion %']:.1f}% changed pixels")
    vectors, points, pred = motion_for_frame(path, max_frames, t, method, block, search)
    diff = codec.frame_difference(frames[t], frames[t - 1])
    residual = np.abs(frames[t] - pred)

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    show_image(axes[0, 0], frames[t - 1], f"Previous frame ({t - 1})")
    show_image(axes[0, 1], frames[t], f"Current frame ({t})")
    show_image(axes[1, 0], diff, f"|Difference|, PSNR {codec.psnr(frames[t], frames[t - 1]):.1f} dB", "magma", 100)
    show_image(axes[1, 1], residual, f"|Residual after ME|, PSNR {codec.psnr(frames[t], pred):.1f} dB", "magma", 100)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("The difference and residual use the same colour scale (0–100): darker means a better prediction.")

    fig, ax = plt.subplots(figsize=(9, 7))
    show_image(ax, frames[t], f"Motion vectors ({method}, {points / vectors[..., 0].size:.1f} search points per block)")
    ys, xs = np.mgrid[0:vectors.shape[0], 0:vectors.shape[1]] * block + block / 2
    moving = (vectors != 0).any(axis=2)
    ax.quiver(xs[moving] + vectors[..., 1][moving], ys[moving] + vectors[..., 0][moving],
              -vectors[..., 1][moving], -vectors[..., 0][moving],
              color="#f47230", angles="xy", scale_units="xy", scale=0.5, width=0.005)
    st.pyplot(fig)
    st.caption("Arrows show where each block moved from the previous frame (drawn at 2x length). "
               "Blocks without an arrow did not move.")

else:
    p_frames = tuple(int(i) for i in df.index[df["type"] == "P"]) or tuple(range(1, len(frames)))
    st.write(f"All methods are run on the {len(p_frames)} frame pairs the codec classified as P-frames. "
             "**No ME** is the plain frame difference, shown as a baseline.")
    with st.spinner("Running all motion estimation methods (full search is slow)..."):
        result = run_comparison(path, max_frames, p_frames, block, search)
    st.dataframe(result.round(2), hide_index=True)
    labels = result["method"].tolist()
    for column, title, fmt in [("PSNR (dB)", "Prediction PSNR (dB, higher is better)", "{:.1f}"),
                               ("search points per block", "Search points per block (lower is cheaper)", "{:.0f}"),
                               ("ms per frame", "Time per frame in ms (lower is faster)", "{:.0f}")]:
        fig, ax = plt.subplots(figsize=(9, 2.4))
        bar_chart(ax, labels, result[column].tolist(), title, fmt)
        st.pyplot(fig)
