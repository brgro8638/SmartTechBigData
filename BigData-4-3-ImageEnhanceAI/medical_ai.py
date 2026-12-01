import streamlit as st
from PIL import Image
import subprocess
import tempfile
import os
import io
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Medical AI Enhancement", layout="wide")
st.title("Medical Image Enhancement with AI")

uploaded = st.file_uploader(
    "Upload a medical image",
    type=["png", "jpg", "jpeg"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")

    st.subheader("Original Image")
    st.image(image, width=350)

    if st.button("Enhance Image"):
        with st.spinner("Processing image with Real-ESRGAN..."):
            with tempfile.TemporaryDirectory() as folder:
                input_path = os.path.join(folder, "input.png")
                output_path = os.path.join(folder, "output.png")

                image.save(input_path)

                exe_path = os.path.join(BASE_DIR, "realesrgan-ncnn-vulkan.exe")

                if not os.path.isfile(exe_path):
                    st.error(f"Can't find programfile: {exe_path}")
                    st.stop()

                command = [
                    exe_path,
                    "-i", input_path,
                    "-o", output_path,
                    "-n", "realesrgan-x4plus",
                    "-s", "4",
                    "-m", os.path.join(BASE_DIR, "models")
                ]

                try:
                    subprocess.run(
                        command,
                        check=True,
                        capture_output=True,
                        text=True,
                        cwd=BASE_DIR
                    )

                    result = Image.open(output_path).copy()

                    col1, col2 = st.columns(2)

                    with col1:
                        st.subheader("Original")
                        st.image(image, use_container_width=True)

                    with col2:
                        st.subheader("AI Enhanced")
                        st.image(result, use_container_width=True)

                    st.write("Original resolution:", image.size)
                    st.write("Enhanced resolution:", result.size)

                    buffer = io.BytesIO()
                    result.save(buffer, format="PNG")

                    st.download_button(
                        "Download Enhanced Image",
                        data=buffer.getvalue(),
                        file_name="enhanced_image.png",
                        mime="image/png"
                    )

                    st.success("Image enhancement completed!")

                except Exception as e:
                    st.error(f"Error: {e}")