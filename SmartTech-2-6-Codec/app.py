"""GUI for the differential video codec.   Start it with:   python app.py

It opens in your web browser (Streamlit). Pick a video, choose the number of frames, press
"Run codec" and browse the results. The codec itself lives in codec.py.
"""
import os
import subprocess
import sys

# `python app.py` -> start Streamlit with this file. (Under `streamlit run app.py`,
# streamlit is already imported, so this block is skipped and the GUI below runs.)
if __name__ == "__main__" and "streamlit" not in sys.modules:
    import importlib.util
    if importlib.util.find_spec("streamlit") is None:
        sys.exit("This GUI needs Streamlit. Install the requirements first:\n"
                 "    pip install -r requirements.txt")
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__),
                              "--browser.gatherUsageStats", "false",
                              "--server.maxUploadSize", "2000"]))

import tempfile

import matplotlib.pyplot as plt
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codec 

VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "webm", "m4v"]
SYNTH_MAX = 100

def show(fig):
    """Show a matplotlib figure and free it."""
    st.pyplot(fig)
    plt.close(fig)

def save_upload(up):
    """Write an uploaded video to a temp file once (OpenCV needs a path)."""
    key = (up.name, up.size)
    if st.session_state.get("upload_key") != key:
        folder = tempfile.mkdtemp(prefix="codec_gui_")
        path = os.path.join(folder, "input" + os.path.splitext(up.name)[1])
        with open(path, "wb") as f:
            f.write(up.getbuffer())
        st.session_state["upload_key"], st.session_state["upload_path"] = key, path
    return st.session_state["upload_path"]

# page
st.set_page_config(page_title="Differential video codec", layout="wide")
st.title("Differential video codec")
st.caption("Adaptive I / D / P frames with block-based motion estimation and compensation")

sb = st.sidebar

# 1. video
sb.header("1. Video")
source = sb.radio("Source", ["Upload a video", "Path on this computer", "Synthetic demo clip"])
synthetic = source == "Synthetic demo clip"
path, total = None, None
if source == "Upload a video":
    up = sb.file_uploader("Video file", type=VIDEO_TYPES)
    if up is not None:
        path = save_upload(up)
elif source == "Path on this computer":
    typed = sb.text_input("Full path to a video file").strip().strip('"')
    if typed:
        if os.path.isfile(typed):
            path = typed
        else:
            sb.error("File not found.")
if path:
    vi = codec.video_info(path)
    if vi["frames"] > 0:
        total = vi["frames"]
    sb.caption(f"{vi['size'][0]}x{vi['size'][1]} px, {vi['fps']:.1f} fps, "
               f"{total if total else 'unknown number of'} frames. "
               f"It is converted to grayscale {codec.W}x{codec.H} for coding.")
ready = synthetic or path is not None

# 2. frames
sb.header("2. Frames")
max_frames = SYNTH_MAX if synthetic else (total or 100000)
use_all = sb.checkbox("Use the whole video", value=False, disabled=synthetic)
n_frames = sb.number_input("Number of frames", min_value=2, max_value=max(max_frames, 2),
                           value=min(30, max(max_frames, 2)), step=1, disabled=use_all)
if use_all and total and total > 300:
    sb.warning("Long video: coding every frame can take a long time. "
               "Consider turning off the parameter study below.")

# 3. settings
sb.header("3. Codec settings")
with sb.expander("Adjust", expanded=False):
    t_val = st.slider("Pixel threshold T", 0, 60, codec.T,
                      help="Differences of at most T are dropped. Higher = smaller, noisier.")
    b_val = st.selectbox("Block size", [8, 16, 32], index=1)
    r_val = st.slider("Search range R (pixels)", 2, 32, codec.R)
    mad_val = st.slider("Static limit MAD_D", 0.5, 10.0, float(codec.MAD_D), step=0.5,
                        help="Mean |difference| below this may be coded as a D frame.")
    s_val = st.slider("Noise roughness limit", 0.2, 1.4, float(codec.S_NOISE), step=0.05,
                      help="Roughness above this means the difference looks like noise, not motion.")
do_sweep = sb.checkbox("Threshold sweep (extra encodes)", value=False)
do_study = sb.checkbox("Block size / search range study (slow)", value=False)

run = sb.button("Run codec", type="primary", disabled=not ready)
if not ready:
    sb.caption("Choose a video first.")

# run
if run and ready:
    try:
        with st.spinner("Reading video..."):
            if synthetic:
                frames = codec.synthetic(int(n_frames))
            else:
                frames = codec.load_video(path, None if use_all else int(n_frames))
            study_frames = None
            if do_study:
                study_frames = codec.synthetic(int(n_frames), speed=2) if synthetic else frames
        bar = st.progress(0.0, text="Encoding")
        res = codec.analyze(frames, t=t_val, b=b_val, r=r_val, mad_d=mad_val, s_noise=s_val,
                            sweep=do_sweep, study_frames=study_frames,
                            progress=lambda label, frac: bar.progress(min(float(frac), 1.0), text=label))
        bar.empty()
        st.session_state["data"] = dict(res=res, frames=frames, source=source)
    except Exception as e:  # show the problem instead of a stack trace
        st.session_state.pop("data", None)
        st.error(f"Could not run the codec: {e}")

# results
data = st.session_state.get("data")
if data is None:
    st.info("Choose a video in the sidebar and press **Run codec**.")
else:
    res, frames = data["res"], data["frames"]
    info, p, s = res["info"], res["params"], res["summary"]
    n = len(frames)
    types = "".join(x["type"] for x in info)

    st.caption(f"Source: {data['source']} | {n} frames | T={p['t']}, block {p['b']}, range ±{p['r']}, "
               f"MAD_D={p['mad_d']}, roughness limit={p['s_noise']}")
    c = st.columns(4)
    c[0].metric("Compression ratio", f"{s['ratio']:.1f} : 1", help="Raw bytes / bytes of the coded packets.")
    c[1].metric("... with zlib on top", f"{s['ratio_z']:.1f} : 1")
    c[2].metric("Mean PSNR", f"{s['psnr']:.1f} dB")
    c[3].metric("Frame types", f"I {types.count('I')} · P {types.count('P')} · D {types.count('D')}")
    if res["ok"]:
        st.success("The decoder rebuilt the video from the packets alone, identical to the encoder's reconstruction.")
    else:
        st.error("Decoder output differs from the encoder's reconstruction.")
    with st.expander("Frame type sequence"):
        st.code(types, language=None)

    tabs = st.tabs(["Frame pair", "Statistics", "Frame sizes", "Reconstruction", "Parameter study"])

    with tabs[0]:
        first_p = next((k for k, x in enumerate(info) if x["type"] == "P"), 1)
        if n > 2:
            i = st.slider("Frame (compared with the previous reconstructed frame)", 1, n - 1,
                          min(first_p, n - 1), key="pair_i")
        else:
            i = 1
        fig = codec.fig_pair(frames, res["recon"], info, p["t"], p["b"], p["r"], i)
        show(fig)
        st.caption("Top row: plain difference. Bottom row: after block motion compensation. "
                   "Only the white pixels in the right-most panels are stored.")

    with tabs[1]:
        show(codec.fig_stats(info, res["sweep"], p["t"]))
        if res["sweep"] is None:
            st.caption("Turn on the threshold sweep to see the threshold trade-off.")

    with tabs[2]:
        show(codec.fig_sizes(info, res["psnrs"], *frames[0].shape))

    with tabs[3]:
        k = st.slider("Frame", 0, n - 1, min(first_p, n - 1), key="recon_k") if n > 1 else 0
        show(codec.fig_recon(frames, res["dec"], info, p["t"], [k]))

    with tabs[4]:
        if res["study"] is None:
            st.info("Turn on the block size / search range study in the sidebar and run again.")
        else:
            show(codec.fig_params(res["study"]))
            st.table(codec.study_rows(res["study"]))
            if data["source"] == "Synthetic demo clip":
                st.caption("For the demo clip this study uses a faster-moving variant so the search range matters.")
