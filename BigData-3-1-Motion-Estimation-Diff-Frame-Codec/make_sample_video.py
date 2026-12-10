#Co-Authored with Claude Code
"""Generate a synthetic grayscale test clip (sample.mp4) whose segments trigger all three frame types.

Frames  0-14: static scene A             -> D-frames
Frames 15-39: objects moving in scene A  -> P-frames
Frame     40: scene cut to scene B       -> I-frame
Frames 41-59: objects moving in scene B  -> P-frames
Frames 60-69: fast camera pan            -> I-frames ("too much motion")
Frames 70-79: static scene B             -> D-frames
"""

import os

import cv2
import numpy as np

W, H = 320, 240
rng = np.random.default_rng(0)


def texture(h, w, blur=5, low=40, high=200):
    """Smooth random texture so that blocks are distinguishable for block matching."""
    t = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), blur)
    t = (t - t.min()) / (t.max() - t.min())
    return low + t * (high - low)


def paste(frame, patch, y, x):
    """Paste a patch into the frame, clipped at the frame border."""
    ph, pw = patch.shape
    y0, x0, y1, x1 = max(y, 0), max(x, 0), min(y + ph, H), min(x + pw, W)
    if y0 < y1 and x0 < x1:
        frame[y0:y1, x0:x1] = patch[y0 - y:y1 - y, x0 - x:x1 - x]


scene_a = texture(H, W)
scene_b = texture(H, W + 400, blur=3)
objects = [texture(80, 80, blur=3, low=150, high=255), texture(90, 60, blur=3, low=0, high=90),
           texture(70, 70, blur=2, low=100, high=255)]


def moving_objects(background, t, speed):
    """Draw the objects at their position for time step t on top of the background."""
    frame = background.copy()
    paste(frame, objects[0], 40, 20 + speed * t)
    paste(frame, objects[1], 140 - speed * t // 2, 250 - speed * t)
    paste(frame, objects[2], 20 + speed * t // 2, 150)
    return frame


frames = []
for t in range(80):
    if t < 15:
        f = moving_objects(scene_a, 0, 0)
    elif t < 40:
        f = moving_objects(scene_a, t - 15, 3)
    elif t < 60:
        f = moving_objects(scene_b[:, :W], t - 40, 4)
    elif t < 70:
        f = scene_b[:, 12 * (t - 59):12 * (t - 59) + W]
    else:
        f = scene_b[:, 120:120 + W]
    f = np.clip(f + rng.normal(0, 2, f.shape), 0, 255).astype(np.uint8)
    frames.append(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample.mp4")
writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
for f in frames:
    writer.write(f)
writer.release()
print("Wrote sample.mp4 with", len(frames), "frames")
