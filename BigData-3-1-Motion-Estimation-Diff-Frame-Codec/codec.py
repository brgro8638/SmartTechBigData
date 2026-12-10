"""Simplified HEVC-style video codec built around frame differencing and block-matching motion estimation.

Each frame is coded as one of three types, decided by how much motion the absolute frame difference shows:
    D - little motion: the plain difference to the previous frame is coded
    P - moderate motion: block-matching motion estimation + residual is coded
    I - too much motion (or first frame): the frame is coded on its own
"""

import time

import cv2
import numpy as np
import pandas as pd

FRAME_SIZE = (320, 240)

SQUARE = [(0, 0), (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
LARGE_DIAMOND = [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (-1, 1), (1, -1), (1, 1)]
SMALL_DIAMOND = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
LARGE_HEXAGON = [(0, 0), (0, -2), (0, 2), (-2, -1), (-2, 1), (2, -1), (2, 1)]


def read_video(path, max_frames=80):
    """Read a video and return a list of grayscale float32 frames resized to FRAME_SIZE."""
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(cv2.resize(gray, FRAME_SIZE).astype(np.float32))
    cap.release()
    return frames


def frame_difference(cur, prev):
    """Absolute pixel-wise difference between two frames."""
    return np.abs(cur - prev)


def motion_score(diff, pixel_threshold=15):
    """Fraction of pixels whose difference exceeds pixel_threshold (0 = static, 1 = everything changed)."""
    return float((diff > pixel_threshold).mean())


def classify_frame(score, low, high):
    """Pick the frame type from the motion score: D below low, I above high, P in between."""
    if score < low:
        return "D"
    if score > high:
        return "I"
    return "P"


def psnr(a, b):
    """Peak signal-to-noise ratio in dB between two 8-bit frames."""
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


def entropy_bits(values):
    """Shannon entropy in bits per symbol: the size an ideal entropy coder would reach."""
    _, counts = np.unique(values, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


# ---------- Block-matching motion estimation ----------

def _make_cost(cur_block, ref, y, x, search):
    """Return a cached SAD cost function cost(dy, dx) for one block, plus its cache.

    Candidates outside the search window or the frame cost infinity.
    """
    h, w = ref.shape
    b = cur_block.shape[0]
    cache = {}

    def cost(dy, dx):
        if (dy, dx) not in cache:
            ry, rx = y + dy, x + dx
            if abs(dy) > search or abs(dx) > search or ry < 0 or rx < 0 or ry + b > h or rx + b > w:
                cache[(dy, dx)] = np.inf
            else:
                cache[(dy, dx)] = float(np.abs(cur_block - ref[ry:ry + b, rx:rx + b]).sum())
        return cache[(dy, dx)]

    return cost, cache


def _best(cost, center, pattern):
    """Best candidate of a search pattern placed at center (the center wins ties)."""
    return min(((center[0] + dy, center[1] + dx) for dy, dx in pattern), key=lambda v: cost(*v))


def full_search(cost, search):
    """Exhaustive block matching: test every displacement in the search window."""
    window = [(dy, dx) for dy in range(-search, search + 1) for dx in range(-search, search + 1)]
    return _best(cost, (0, 0), [(0, 0)] + window)


def three_step_search(cost, search):
    """Three-step search: test 9 points, move to the best, halve the step size, repeat until step 1."""
    center = (0, 0)
    step = max(1, 2 ** (int(np.log2(search + 1)) - 1))
    while step >= 1:
        center = _best(cost, center, [(dy * step, dx * step) for dy, dx in SQUARE])
        step //= 2
    return center


def diamond_search(cost, search):
    """Diamond search: move the large diamond until its center is best, then refine with the small diamond."""
    center = (0, 0)
    while (best := _best(cost, center, LARGE_DIAMOND)) != center:
        center = best
    return _best(cost, center, SMALL_DIAMOND)


def hexagon_search(cost, search):
    """Hexagon-based search: move the large hexagon until its center is best, then refine with the small diamond."""
    center = (0, 0)
    while (best := _best(cost, center, LARGE_HEXAGON)) != center:
        center = best
    return _best(cost, center, SMALL_DIAMOND)


METHODS = {
    "Full search": full_search,
    "Three-step search": three_step_search,
    "Diamond search": diamond_search,
    "Hexagon search": hexagon_search,
}


def estimate_motion(cur, ref, method="Diamond search", block=16, search=7):
    """Estimate one motion vector (dy, dx) per block.

    Returns the vectors as a (rows, cols, 2) array and the number of SAD evaluations used.
    """
    rows, cols = cur.shape[0] // block, cur.shape[1] // block
    vectors = np.zeros((rows, cols, 2), dtype=int)
    points = 0
    for i in range(rows):
        for j in range(cols):
            y, x = i * block, j * block
            cost, cache = _make_cost(cur[y:y + block, x:x + block], ref, y, x, search)
            vectors[i, j] = METHODS[method](cost, search)
            points += sum(np.isfinite(c) for c in cache.values())
    return vectors, points


def compensate(ref, vectors, block=16):
    """Build the motion-compensated prediction by copying each displaced block from the reference."""
    pred = ref.copy()
    for i in range(vectors.shape[0]):
        for j in range(vectors.shape[1]):
            y, x = i * block, j * block
            dy, dx = vectors[i, j]
            pred[y:y + block, x:x + block] = ref[y + dy:y + dy + block, x + dx:x + dx + block]
    return pred


# ---------- Codec ----------

def encode_video(frames, low=0.02, high=0.40, method="Diamond search", block=16, search=7,
                 pixel_threshold=15, q=8):
    """Encode and decode the frames with the simplified codec.

    Residuals are quantised with step q and their size is estimated with entropy_bits.
    The decoder's reconstruction is used as reference, as in a real codec.
    Returns a DataFrame with one row per frame, the reconstructed frames and the motion vectors of P-frames.
    """
    rows, recon, vectors_by_frame = [], [], {}
    mv_bits = int(np.ceil(np.log2(2 * search + 1)))
    for t, frame in enumerate(frames):
        score = 1.0 if t == 0 else motion_score(frame_difference(frame, frames[t - 1]), pixel_threshold)
        ftype = "I" if t == 0 else classify_frame(score, low, high)
        side_bits = 0
        if ftype == "I":
            pred = np.zeros_like(frame)
        elif ftype == "D":
            pred = recon[t - 1]
        else:
            vectors, _ = estimate_motion(frame, recon[t - 1], method, block, search)
            pred = compensate(recon[t - 1], vectors, block)
            vectors_by_frame[t] = vectors
            side_bits = vectors.size * mv_bits
        q_residual = np.round((frame - pred) / q).astype(int)
        rec = np.clip(pred + q_residual * q, 0, 255)
        recon.append(rec)
        bits = entropy_bits(q_residual) * q_residual.size + side_bits
        rows.append({"frame": t, "type": ftype, "motion %": 100 * score,
                     "bits per pixel": bits / frame.size, "PSNR (dB)": psnr(frame, rec)})
    return pd.DataFrame(rows), recon, vectors_by_frame


def compare_methods(frames, indices, block=16, search=7):
    """Run every ME method on the frame pairs (t-1, t) for t in indices and average the results.

    A "No ME" row (zero motion, i.e. the plain frame difference) is included as a baseline.
    """
    n_blocks = (frames[0].shape[0] // block) * (frames[0].shape[1] // block)
    rows = []
    for name in ["No ME"] + list(METHODS):
        psnrs, mads, points = [], [], 0
        start = time.perf_counter()
        for t in indices:
            if name == "No ME":
                pred = frames[t - 1]
            else:
                vectors, p = estimate_motion(frames[t], frames[t - 1], name, block, search)
                pred = compensate(frames[t - 1], vectors, block)
                points += p
            psnrs.append(psnr(frames[t], pred))
            mads.append(float(np.mean(np.abs(frames[t] - pred))))
        rows.append({"method": name,
                     "PSNR (dB)": np.mean(psnrs),
                     "MAD": np.mean(mads),
                     "search points per block": points / (n_blocks * len(indices)),
                     "ms per frame": 1000 * (time.perf_counter() - start) / len(indices)})
    return pd.DataFrame(rows)
