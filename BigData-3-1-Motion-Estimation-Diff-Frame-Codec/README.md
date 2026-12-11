# Motion Estimation Video Codec

A simplified HEVC-style video codec that uses the difference between consecutive frames to decide how each frame is coded, and compares block-matching motion estimation (ME) methods.

## What it does

1. Reads a video as grayscale frames (resized to 320×240).
2. Computes the absolute difference `|frame_t - frame_{t-1}|` and counts the share of pixels that changed by more than a threshold (the *motion score*).
3. Chooses a frame type from the motion score:
   - **D-frame** (below the low threshold): little motion, so the plain difference frame is coded.
   - **P-frame** (between the thresholds): block-matching ME finds a motion vector per block, and the motion-compensated residual plus the vectors are coded.
   - **I-frame** (above the high threshold, or the first frame): too much motion, so the frame is coded on its own.
4. Quantises the residual, reconstructs the frame as a decoder would, and estimates the size in bits from the entropy of the quantised values.
5. Compares four ME methods on the P-frames: **full search**, **three-step search**, **diamond search** and **hexagon search**. The plain frame difference ("No ME") is included as a baseline.

Simplifications compared to real HEVC: there is no DCT and no real entropy coder (the size is an entropy estimate), blocks have a fixed size, only integer-pixel motion is used, and there are no B-frames.

## Files

| File | Purpose |
|---|---|
| `codec.py` | Backend: frame differencing, frame type decision, ME methods, encoder and method comparison |
| `app.py` | Streamlit frontend with the plots and controls |
| `make_sample_video.py` | Generates `sample.mp4`, a synthetic clip with static, moving, scene-cut and fast-pan segments, so all frame types appear |

## Setup

Requires Python 3.9 or newer. Run these commands in the project folder. A virtual environment keeps the packages separate from other Python installs (such as Anaconda's base environment), so nothing there gets upgraded.

1. Create and activate the virtual environment.

   Linux / macOS:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   Windows (PowerShell):

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   Windows (Command Prompt):

   ```bat
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```

2. Install the packages, generate the sample clip and start the app (same on all systems):

   ```bash
   pip install -r requirements.txt
   python make_sample_video.py
   streamlit run app.py
   ```

Next time, only the activate command from step 1 and `streamlit run app.py` are needed.

If PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt instead.

The app opens in the browser. Use the sidebar to upload your own video or to change the thresholds, ME method, block size, search range and quantisation step.

## The app

- **Codec overview:** frame type counts, compression ratio and PSNR, plus per-frame charts of motion score and bits per pixel.
- **Frame inspector:** the previous and current frame, the difference frame, the residual after motion compensation, and the motion vectors.
- **ME method comparison:** prediction PSNR, search points per block and run time for each method.
