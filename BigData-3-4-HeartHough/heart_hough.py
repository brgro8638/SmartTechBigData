import streamlit as st
import cv2
import numpy as np

st.set_page_config(page_title="Heart Hough Detection", layout="wide")
st.title("Heart Detection - Hough Transform")
st.write("Detect the heart centre using circles and ellipses")


uploaded = st.file_uploader(
    "Upload a Herzinfarkt image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
)

def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (400, 400))
    gray = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(gray)
    blur = cv2.GaussianBlur(gray, (7, 7), 1.5)
    edges = cv2.Canny(blur, 40, 100)
    return blur, edges

def circle_detection(gray):
    for threshold in [35, 25, 18]:
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=50,
            param1=100,
            param2=threshold,
            minRadius=20,
            maxRadius=150
        )

        if circles is not None:
            circles = np.round(circles[0]).astype(int)
            return circles

    return None

def ellipse_detection(edges, circle):
    height, width = edges.shape
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)

    if circle is not None:
        cx, cy, r = map(int, circle)
        centers = [
            (cx + dx, cy + dy)
            for dx in [-10, 0, 10]
            for dy in [-10, 0, 10]
        ]
        radii = [max(15, int(r * f))
                 for f in [0.75, 1.0, 1.25]]

    else:
        centers = [
            (x, y)
            for x in range(width // 4, 3 * width // 4, 20)
            for y in range(height // 4, 3 * height // 4, 20)
        ]
        radii = [30, 50, 70, 90, 110]

    best = None
    best_score = -1
    angles = np.linspace(0, 2 *np.pi, 120)
    cos_t = np.cos(angles)
    sin_t = np.sin(angles)

    for cx, cy in centers:
        for r in radii:
            for ratio in [0.65, 0.8, 1.0, 1.2, 1.4]:
                a = r
                b = r * ratio

                for rotation in [0, 45, 90, 135]:
                    phi = np.deg2rad(rotation)

                    xs = cx + (
                        a * cos_t * np.cos(phi)
                        - b * sin_t * np.sin(phi)
                    )

                    ys = cy + (
                        a * cos_t * np.sin(phi)
                        + b * sin_t * np.cos(phi)
                    )

                    xi = np.round(xs).astype(int)
                    yi = np.round(ys).astype(int)

                    valid = (
                        (xi >= 0) & (xi < width) &
                        (yi >= 0) & (yi < height)
                    )

                    if np.mean(valid) < 0.95:
                        continue

                    score = np.mean(distance[yi[valid], xi[valid]] < 3)

                    if score > best_score:
                        best_score = score
                        best = (
                            int(cx), int(cy),
                            int(a), int(b), rotation
                        )
    return best, best_score

if uploaded is not None:
    data = np.frombuffer(uploaded.read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        st.error("Could not read the image")
        st.stop()

    gray, edges = preprocess(image)
    original = cv2.cvtColor(
        cv2.resize(image, (400, 400)),
        cv2.COLOR_BGR2RGB
    )

    st.subheader("1. Preprocessing")
    col1, col2, col3 = st.columns(3)
    col1.image(original, caption="Original")
    col2.image(gray, caption="Filtered", clamp=True)
    col3.image(edges, caption="Edges", clamp=True)

    if st.button("Run detection"):
        with st.spinner("Analyzing image..."):
            circles = circle_detection(gray)
            circle_result = original.copy()
            ellipse_result = original.copy()

            best_circle = None

            if circles is not None:
                st.write("Cirlce candidates:", circles.tolist())
                best_circle = min(
                    circles,
                    key=lambda c:
                    (c[0] - 200) **2 + (c[1] - 160) **2
                )

                x, y, r = map(int, best_circle)

                cv2.circle(
                    circle_result, (x, y), r,
                    (0, 255, 0), 2
                )
                cv2.circle(
                    circle_result, (x, y), 4,
                    (255, 0, 0), -1
                )

            ellipse, score = ellipse_detection(edges, best_circle)

            if ellipse is not None:
                ex, ey, a, b, rotation = ellipse
                cv2.ellipse(
                    ellipse_result,
                    (ex, ey), (a, b),
                    rotation, 0, 360,
                    (0, 255, 0), 2
                )
                cv2.circle(
                    ellipse_result, (ex, ey), 4,
                    (255, 0, 0), -1
                )

        st.subheader("2. Detection results")
        left, right = st.columns(2)

        with left:
            st.image(circle_result, caption="Circle Hough")

            if best_circle is not None:
                st.success(
                    f"Circle centre: ({x}, {y}), radius: {r}"
                )

            else:
                st.warning("No circle detected")

        with right:
            st.image(ellipse_result, caption="Ellipse Hough")

            if ellipse is not None:
                st.success(
                    f"Ellipse centre: ({ex}, {ey})"
                    f" | Edge support: {score:.1%}"
                )

            else:
                st.warning("No ellipse detected")

        st.subheader("3. Comparison")

        if best_circle is not None and ellipse is not None:
            difference = np.hypot(x - ex, y - ey)
            st.write(
                f"Difference between centres: "
                f"{difference:.1f} pixels"
            )
        
        else:
            st.write(
                "Comparison unavailable because one "
                "of the methods did not detect a shape"
            )
        
        st.info(
            "The detected centre is an estimate. "
            "Verify visually that the detected shape "
            "actually corresponds to the heart"
        )