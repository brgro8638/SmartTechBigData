import streamlit as st
import cv2
import numpy as np
import pydicom
import tempfile
import os

st.set_page_config(page_title="Feature Extraction", layout="wide")
st.title("Medical Feature Extraction and Matching")

sift = cv2.SIFT_create()
matcher = cv2.BFMatcher(cv2.NORM_L2)

def read_image(file):
    if file.name.lower().endswith(".dcm"):
        file.seek(0)
        ds = pydicom.dcmread(file, force=True)
        img = ds.pixel_array.astype(np.float32)
        img = cv2.normalize(
            img, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)

        if ds.PhotometricInterpretation == "MONOCHROME1":
            img = 255 - img

        return img

    return cv2.imdecode(
        np.frombuffer(file.getvalue(), np.uint8),
        cv2.IMREAD_GRAYSCALE
    )

def segment(img):
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    _, mask = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    roi = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    for c in contours:
        if cv2.contourArea(c) > 100:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(
                roi, (x, y), (x+w, y+h),
                (0, 255, 0), 2
            )

    return mask, roi

def extract(img):
    kp, des = sift.detectAndCompute(img, None)

    result = cv2.drawKeypoints(
        img, kp, None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    return kp, des, result

def match(img1, img2):
    kp1, des1, _ = extract(img1)
    kp2, des2, _ = extract(img2)

    good = []

    if des1 is not None and des2 is not None:
        matches = matcher.knnMatch(des1, des2, k=2)

        for pair in matches:
            if len(pair) == 2:
                m, n = pair

                if m.distance < 0.75 * n.distance:
                    good.append(m)

    result = cv2.drawMatches(
        img1, kp1, img2, kp2,
        good, None,
        matchColor=(0, 255, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    st.image(result, channels="BGR",
             caption="Feature matching")
    st.write("Good matches:", len(good))

def show_results(img):
    kp, _, features = extract(img)
    mask, roi = segment(img)

    c1, c2, c3, c4 = st.columns(4)

    c1.image(img, caption="Original")
    c2.image(features, caption="SIFT features")
    c3.image(mask, caption="Segmentation")
    c4.image(roi, caption="Regions of interest")

    st.write("Detected features:", len(kp))

mode = st.sidebar.radio(
    "Select mode",
    ["Medical images", "Video"]
)

if mode == "Medical images":
    files = st.file_uploader(
        "Upload medical images",
        type=["dcm", "png", "jpg", "jpeg"],
        accept_multiple_files=True
    )

    if files: 
        index = st.selectbox(
            "Select image",
            range(len(files)),
            format_func=lambda i: files[i].name
        )

        img1 = read_image(files[index])
        show_results(img1)

        if len(files) > 1:
            index2 = st.selectbox(
                "Select image to match",
                range(len(files)),
                index=1,
                format_func=lambda i: files[i].name
            )

            img2 = read_image(files[index2])
            match(img1, img2)

else:
    video = st.file_uploader(
        "Upload video",
        type=["mp4", "avi", "mov"]
    )

    if video:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=os.path.splitext(video.name)[1]
        ) as tmp:
            tmp.write(video.getvalue())
            path = tmp.name

        cap = cv2.VideoCapture(path)
        frames = []

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            frames.append(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            )

        cap.release()
        os.remove(path)

        if len(frames) >= 3:
            i = st.slider(
                "Select video frame",
                2, len(frames)-1, 2
            )

            previous = frames[i-1]
            current = frames[i]

            st.subheader("Video feature extraction")
            show_results(current)

            st.subheader("Video feature matching")
            match(previous, current)

            diff1 = cv2.absdiff(frames[i-2], previous)
            diff2 = cv2.absdiff(previous, current)

            st.subheader("Differential frame extraction")
            show_results(diff2)

            st.subheader("Differential frame matching")
            match(diff1, diff2)

        else:
            st.warning("Video must contain at least 3 frames.")