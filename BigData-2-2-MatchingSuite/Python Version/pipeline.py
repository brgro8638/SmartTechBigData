"""Image-processing pipeline (OpenCV only, no GUI code).

Pipeline:  gray + blur -> segmentation -> morphology -> ROIs (contours)
           -> feature detection (SIFT / ORB / Shi-Tomasi) -> matching
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np

SEGMENTATION_METHODS = ["Otsu", "Manual threshold", "Adaptive (Gaussian)"]
MORPH_OPS = {
    "None": None,
    "Erosion": cv2.MORPH_ERODE,
    "Dilation": cv2.MORPH_DILATE,
    "Opening": cv2.MORPH_OPEN,    # erosion followed by dilation
    "Closing": cv2.MORPH_CLOSE,   # dilation followed by erosion
}
KERNEL_SHAPES = {
    "Rectangle": cv2.MORPH_RECT,
    "Ellipse": cv2.MORPH_ELLIPSE,
    "Cross": cv2.MORPH_CROSS,
}
DETECTORS = ["SIFT", "ORB", "Shi-Tomasi"]

# I/O helpers
def load_image(path: str, max_side: int = 800) -> np.ndarray:
    """Read an image (works with non-ASCII paths) and shrink it for speed."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    scale = max_side / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img

def save_image(path: str, img: np.ndarray) -> None:
    ext = "." + path.rsplit(".", 1)[-1] if "." in path else ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError(f"Could not encode image as {ext}")
    buf.tofile(path)

# Preprocessing, segmentation, morphology
def preprocess(img: np.ndarray, blur_k: int = 1) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if blur_k > 1:
        gray = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)
    return gray

def segment(gray: np.ndarray, method: str, thresh: int = 127, invert: bool = False) -> np.ndarray:
    """Return a binary mask (255 = foreground)."""
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if method == "Otsu":
        _, mask = cv2.threshold(gray, 0, 255, mode + cv2.THRESH_OTSU)
    elif method == "Manual threshold":
        _, mask = cv2.threshold(gray, thresh, 255, mode)
    elif method == "Adaptive (Gaussian)":
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode, 35, 5)
    else:
        raise ValueError(f"Unknown segmentation method: {method}")
    return mask

def morphology(mask: np.ndarray, op: str, shape: str, ksize: int, iterations: int) -> np.ndarray:
    if MORPH_OPS[op] is None:
        return mask.copy()
    kernel = cv2.getStructuringElement(KERNEL_SHAPES[shape], (ksize, ksize))
    return cv2.morphologyEx(mask, MORPH_OPS[op], kernel, iterations=iterations)

# Regions of interest
def find_rois(mask: np.ndarray, min_area: int):
    """Contours of the white blobs larger than min_area.

    Returns (contours, bounding boxes, filled ROI mask).
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    boxes = [cv2.boundingRect(c) for c in contours]
    roi_mask = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(roi_mask, contours, -1, 255, cv2.FILLED)
    return contours, boxes, roi_mask

def draw_rois(img: np.ndarray, contours, boxes) -> np.ndarray:
    out = img.copy()
    cv2.drawContours(out, contours, -1, (0, 255, 0), 1)
    for i, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(out, str(i + 1), (x + 3, y + 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return out

# Feature detection
def detect(gray: np.ndarray, detector: str, max_features: int, mask: np.ndarray | None = None):
    """Return (keypoints, descriptors). Descriptors may be None if nothing found."""
    if mask is not None and not mask.any():
        return [], None

    if detector == "SIFT":
        return _as_list(cv2.SIFT_create(nfeatures=max_features).detectAndCompute(gray, mask))
    if detector == "ORB":
        return _as_list(cv2.ORB_create(nfeatures=max_features).detectAndCompute(gray, mask))
    if detector == "Shi-Tomasi":
        # Shi-Tomasi only finds corners (no descriptors), so we describe them with ORB.
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=max_features, qualityLevel=0.01,
                                      minDistance=7, mask=mask)
        if pts is None:
            return [], None
        kps = [cv2.KeyPoint(float(x), float(y), 15) for x, y in pts.reshape(-1, 2)]
        return _as_list(cv2.ORB_create().compute(gray, kps))
    raise ValueError(f"Unknown detector: {detector}")

def _as_list(result):
    kps, desc = result
    return list(kps), desc

# Matching
@dataclass
class MatchResult:
    kp_query: list
    kp_scene: list
    good: list                      # matches that passed the ratio test
    homography: np.ndarray | None   # maps query -> scene
    inliers: np.ndarray | None      # bool mask over `good`

def match_query(query: np.ndarray, scene: np.ndarray, detector: str, max_features: int,
                ratio: float, scene_mask: np.ndarray | None = None) -> MatchResult:
    kq, dq = detect(preprocess(query), detector, max_features)
    ks, ds = detect(preprocess(scene), detector, max_features, scene_mask)

    good = []
    if dq is not None and ds is not None and len(dq) >= 2 and len(ds) >= 2:
        norm = cv2.NORM_L2 if detector == "SIFT" else cv2.NORM_HAMMING
        pairs = cv2.BFMatcher(norm).knnMatch(dq, ds, k=2)
        # Lowe's ratio test: keep a match only if it is clearly better than the 2nd best
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]

    H, inliers = None, None
    if len(good) >= 4:
        src = np.float32([kq[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([ks[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is not None:
            h, w = query.shape[:2]
            corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
            quad = cv2.perspectiveTransform(corners, H)
            if cv2.isContourConvex(np.int32(quad)):
                inliers = inl.ravel().astype(bool)
            else:  # degenerate homography -> treat as "not found"
                H = None
    return MatchResult(kq, ks, good, H, inliers)

def draw_match_result(query: np.ndarray, scene: np.ndarray, res: MatchResult) -> np.ndarray:
    scene_vis = scene.copy()
    good = res.good
    if res.homography is not None:
        h, w = query.shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        quad = cv2.perspectiveTransform(corners, res.homography)
        cv2.polylines(scene_vis, [np.int32(quad)], True, (0, 255, 0), 3, cv2.LINE_AA)
        good = [m for m, ok in zip(res.good, res.inliers) if ok]
    return cv2.drawMatches(query, res.kp_query, scene_vis, res.kp_scene, good, None,
                           matchColor=(0, 255, 255),
                           flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
