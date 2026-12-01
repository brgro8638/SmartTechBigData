import streamlit as st
import numpy as np
import pydicom
import zipfile
import io
import cv2
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter
from sklearn.mixture import GaussianMixture

st.set_page_config(page_title="Brain HMM Segmentation", layout="wide")
st.title("Brain MRI Segmentation using HMM")

uploaded = st.file_uploader("Upload DICOMS-1.zip", type="zip")

def load_images(file, sequence):
    images = []

    with zipfile.ZipFile(file) as z:
        names = sorted([
            n for n in z.namelist()
            if sequence in n and n.lower().endswith(".dcm")
        ])

        for name in names:
            ds = pydicom.dcmread(io.BytesIO(z.read(name)))
            img = ds.pixel_array.astype(np.float32)
            img = img * float(ds.get("RescaleSlope", 1))
            img += float(ds.get("RescaleIntercept", 0))
            images.append(img)
    return images

def viterbi(emissions, penalty=2.0):
    n, k = emissions.shape
    scores = np.zeros((n, k))
    paths = np.zeros((n, k), dtype=np.int8)
    scores[0] = emissions[0]

    for i in range(1, n):
        previous = scores[i - 1][:, None]
        transition = np.full((k, k), -penalty)
        np.fill_diagonal(transition, 0)

        candidates = previous + transition
        paths[i] = np.argmax(candidates, axis=0)
        scores[i] = emissions[i] + np.max(candidates, axis=0)

    result = np.zeros(n, dtype=np.uint8)
    result[-1] = np.argmax(scores[-1])

    for i in range(n - 2, -1, -1):
        result[i] = paths[i + 1, result[i + 1]]

    return result

def segment(image, penalty):
    img = cv2.normalize(
        image, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    img = cv2.resize(img, (192, 192))

    smooth = gaussian_filter(img.astype(float), sigma=1)

    mask = (smooth > 15).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    pixels = smooth[mask > 0].reshape(-1, 1)

    if len(pixels) < 100:
        raise ValueError("Not enough image data.")

    gmm = GaussianMixture(
        n_components=3,
        random_state=42,
        reg_covar=1e-3
    )

    gmm.fit(pixels)

    order = np.argsort(gmm.means_.flatten())

    flat = smooth.reshape(-1, 1)
    log_probs = gmm._estimate_weighted_log_prob(flat)
    emissions = log_probs[:, order].reshape(192, 192, 3)

    initial = np.argmax(emissions, axis=2).astype(np.uint8)

    horizontal = np.zeros((192, 192), dtype=np.uint8)

    for y in range(192):
        horizontal[y] = viterbi(emissions[y], penalty)

    vertical = np.zeros((192, 192), dtype=np.uint8)

    for x in range(192):
        vertical[:, x] = viterbi(emissions[:, x, :], penalty)

    result = initial.copy()
    agreement = horizontal == vertical
    result[agreement] = horizontal[agreement]

    initial[mask == 0] = 3
    result[mask == 0] = 3
    return img, initial, result

if uploaded:
    sequence = st.selectbox(
        "Choose MRI sequence",
        ["MR_Seq._301000_T1_FFE",
         "MR_Seq._302000_eT1W_FFE SENSE"]
    )

    images = load_images(uploaded, sequence)

    if not images:
        st.error("No DICOM images found.")
        st.stop()

    index = st.slider(
        "Choose MRI slice",
        0, len(images) - 1, len(images) // 2
    )

    penalty = st.slider(
        "HMM neighbor strength",
        0.0, 8.0, 2.0, 0.5
    )

    if st.button("Run Segmentation"):
        with st.spinner("Segmenting brain tissue..."):
            original, initial, result = segment(
                images[index], penalty
            )

        colors = np.array([
            [40, 100, 220],
            [40, 190, 90],
            [240, 190, 40],
            [0, 0, 0]
        ], dtype=np.uint8)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(
                original,
                caption="Original MRI",
                width="stretch"
            )

        with col2:
            st.image(
                colors[initial],
                caption="GMM - Without HMM",
                width="stretch"
            )

        with col3:
            st.image(
                colors[result],
                caption="With HMM",
                width="stretch"
            )

        changed = np.mean(
            initial[initial != 3] != result[initial != 3]
        ) * 100

        st.write(f"Pixels changed by HMM: {changed:.2f}%")
        st.write("Blue: low intensity / CSF candidate")
        st.write("Green: medium intensity / gray matter candidate")
        st.write("Yellow: high intensity / white matter candidate")
        st.success("Segmentation completed!")