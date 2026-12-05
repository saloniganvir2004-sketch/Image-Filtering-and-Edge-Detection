import time
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from src.processing import (
    adaptive_threshold, add_noise, apply_filter,
    benchmark_denoisers, connected_components,
    detect_edges, equalize_histogram, fft_filter,
    image_diagnostics, image_metrics, morphology,
)
from src.pipeline import run_pipeline

st.set_page_config(
    page_title="VisionForge Pro",
    page_icon="🔬",
    layout="wide",
)

st.markdown("""
<style>
.block-container {max-width: 1500px; padding-top: 2rem;}
[data-testid="stMetric"] {
    background: #f5f7fa;
    border: 1px solid #e5e9f0;
    padding: 14px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.title("VisionForge Pro")
st.caption("Computer Vision Workbench | Image Enhancement | Segmentation | Benchmarking")

uploaded = st.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
)

if uploaded is None:
    st.info("Upload an image to begin.")
    st.markdown(
        "**Modules:** Image Enhancement · Edge Detection · "
        "Segmentation · Frequency Analysis · Denoising Benchmark · "
        "Pipeline Studio · Image Diagnostics"
    )
    st.stop()

try:
    image = np.array(Image.open(uploaded).convert("RGB"))
except Exception as exc:
    st.error(f"Unable to read image: {exc}")
    st.stop()

with st.sidebar:
    st.header("VisionForge Workbench")
    module = st.radio("Module", [
        "Image Enhancement",
        "Edge Detection",
        "Segmentation",
        "Frequency Analysis",
        "Denoising Benchmark",
        "Pipeline Studio",
        "Image Diagnostics",
    ])
    st.divider()
    st.caption("INPUT IMAGE")
    st.write(f"Resolution: {image.shape[1]} × {image.shape[0]}")
    st.write(f"Channels: {image.shape[2]}")
    st.write(f"Format: {uploaded.type}")


def compare(original, processed, left="Original", right="Processed"):
    c1, c2 = st.columns(2)
    with c1:
        st.subheader(left)
        st.image(original, width="stretch")
    with c2:
        st.subheader(right)
        st.image(processed, width="stretch")


def download(result):
    buffer = BytesIO()
    Image.fromarray(result).save(buffer, format="PNG")
    st.download_button(
        "Download processed image",
        buffer.getvalue(),
        "visionforge-result.png",
        "image/png",
    )


def metrics(original, result):
    values = image_metrics(original, result)
    c1, c2, c3 = st.columns(3)
    c1.metric("MSE", f"{values['MSE']:.3f}")
    c2.metric(
        "PSNR",
        "∞" if np.isinf(values["PSNR"]) else f"{values['PSNR']:.2f} dB",
    )
    c3.metric("SSIM", f"{values['SSIM']:.4f}")


result = None

if module == "Image Enhancement":
    st.header("Image Enhancement")
    method = st.selectbox("Enhancement operator", [
        "CLAHE", "Unsharp Mask", "Mean", "Gaussian",
        "Median", "Bilateral", "Non-Local Means",
        "Laplacian", "LoG",
    ])
    kernel = st.slider("Kernel size", 3, 15, 5, 2)

    start = time.perf_counter()
    result = apply_filter(image, method, kernel)
    elapsed = (time.perf_counter() - start) * 1000

    compare(image, result)
    st.metric("Processing time", f"{elapsed:.2f} ms")

elif module == "Edge Detection":
    st.header("Edge Detection & Gradient Analysis")
    method = st.selectbox("Detector", ["Canny", "Sobel", "Prewitt", "Roberts"])
    c1, c2 = st.columns(2)
    low = c1.slider("Lower threshold", 0, 254, 100)
    high = c2.slider("Upper threshold", 1, 255, 200)

    result = detect_edges(image, method, low, max(low + 1, high))
    compare(image, result, "Input image", f"{method} response")

elif module == "Segmentation":
    st.header("Segmentation & Morphological Analysis")
    task = st.radio(
        "Operation",
        ["Adaptive Thresholding", "Morphology", "Connected Components"],
        horizontal=True,
    )

    if task == "Adaptive Thresholding":
        c1, c2, c3 = st.columns(3)
        method = c1.selectbox("Threshold method", ["Gaussian", "Mean"])
        block = c2.slider("Block size", 3, 31, 11, 2)
        constant = c3.slider("Constant C", -10, 20, 2)
        result = adaptive_threshold(image, method, block, constant)

    elif task == "Morphology":
        c1, c2 = st.columns(2)
        method = c1.selectbox(
            "Operation",
            ["Opening", "Closing", "Gradient", "Top-hat", "Black-hat"],
        )
        kernel = c2.slider("Kernel size", 1, 15, 5, 2)
        result = morphology(image, method, kernel)

    else:
        result, components = connected_components(image)
        st.metric("Detected components", len(components))
        if components:
            st.dataframe(pd.DataFrame(components), width="stretch")

    compare(image, result)

elif module == "Frequency Analysis":
    st.header("Frequency-Domain Analysis")
    st.caption("Fourier Transform · Magnitude Spectrum · Frequency Filtering")

    c1, c2 = st.columns(2)
    mode = c1.selectbox("Frequency filter", ["Low-pass", "High-pass"])
    radius = c2.slider("Frequency radius", 5, 150, 30)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Compute 2D Fourier transform
    fft = np.fft.fft2(gray)
    fft_shift = np.fft.fftshift(fft)

    # Log-scaled magnitude spectrum
    magnitude = np.log1p(np.abs(fft_shift))
    lower, upper = np.percentile(magnitude, [1, 99.7])
    magnitude = np.clip(
        (magnitude - lower) / max(upper - lower, 1e-8), 0, 1
    )
    magnitude = (magnitude * 255).astype(np.uint8)

    # Construct frequency-domain mask
    rows, cols = gray.shape
    cy, cx = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    distance = (x - cx) ** 2 + (y - cy) ** 2
    mask = distance <= radius ** 2

    if mode == "High-pass":
        mask = ~mask

    filtered_fft = fft_shift * mask
    filtered = np.fft.ifft2(
        np.fft.ifftshift(filtered_fft)
    ).real

    result = cv2.normalize(
        filtered, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    # Three-panel analysis
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Original Image")
        st.image(image, width="stretch")

    with col2:
        st.subheader("Fourier Magnitude Spectrum")
        st.image(magnitude, clamp=True, width="stretch")

    with col3:
        st.subheader(f"{mode} Filtered Output")
        st.image(result, clamp=True, width="stretch")

    st.subheader("Frequency Analysis")
    st.write(
        "The centered spectrum represents spatial-frequency components. "
        "The low-pass filter retains low-frequency information, while "
        "the high-pass filter retains high-frequency information."
    )

elif module == "Denoising Benchmark":
    st.header("Denoising Performance Benchmark")
    noise_type = st.selectbox("Noise model", ["Gaussian", "Salt & Pepper"])
    strength = st.slider("Noise strength", 1, 80, 20)

    noisy = add_noise(image, noise_type, strength)

    with st.spinner("Benchmarking denoising algorithms..."):
        rows, outputs = benchmark_denoisers(image, noisy)

    st.subheader("Noisy input")
    st.image(noisy, width="stretch")

    table = pd.DataFrame(rows).sort_values("SSIM", ascending=False)
    st.subheader("Algorithm comparison")
    st.dataframe(table, width="stretch", hide_index=True)

    best = table.iloc[0]["Method"]
    st.success(f"Highest SSIM in this benchmark: {best}")

    selected = st.selectbox(
        "Inspect algorithm",
        list(outputs.keys()),
        index=list(outputs.keys()).index(best),
    )
    result = outputs[selected]
    compare(noisy, result, "Noisy input", selected)

elif module == "Pipeline Studio":
    st.header("Multi-stage Processing Pipeline")
    st.caption("Configure and execute a sequence of image-processing operations.")

    stages = []
    count = st.number_input("Pipeline stages", 1, 5, 2)

    for index in range(int(count)):
        with st.expander(f"Stage {index + 1}", expanded=True):
            operation = st.selectbox(
                f"Operation {index + 1}",
                ["Filter", "Edge Detection", "Histogram Equalisation", "FFT", "Morphology"],
                key=f"operation_{index}",
            )
            params = {}

            if operation == "Filter":
                params["method"] = st.selectbox(
                    f"Filter {index + 1}",
                    ["Gaussian", "Median", "Bilateral", "CLAHE", "Unsharp Mask"],
                    key=f"filter_{index}",
                )
                params["kernel_size"] = 5

            elif operation == "Edge Detection":
                params["method"] = st.selectbox(
                    f"Detector {index + 1}",
                    ["Canny", "Sobel", "Prewitt", "Roberts"],
                    key=f"edge_{index}",
                )

            elif operation == "FFT":
                params["mode"] = st.selectbox(
                    f"FFT mode {index + 1}",
                    ["Low-pass", "High-pass"],
                    key=f"fft_{index}",
                )
                params["radius"] = 30

            elif operation == "Morphology":
                params["method"] = st.selectbox(
                    f"Morphology {index + 1}",
                    ["Opening", "Closing", "Gradient", "Top-hat", "Black-hat"],
                    key=f"morph_{index}",
                )
                params["kernel_size"] = 5

            stages.append({"operation": operation, "params": params})

    try:
        result = run_pipeline(image, stages)
        compare(image, result, "Pipeline input", "Pipeline output")
    except Exception as exc:
        st.error(f"Pipeline error: {exc}")

elif module == "Image Diagnostics":
    st.header("Image Diagnostics & Quality Assessment")
    data = image_diagnostics(image)

    cols = st.columns(3)
    for col, (label, value) in zip(cols, list(data.items())[:3]):
        col.metric(label, value)

    cols = st.columns(3)
    for col, (label, value) in zip(cols, list(data.items())[3:]):
        col.metric(label, f"{value:.3f}")

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    fig = px.histogram(
        x=gray.ravel(),
        nbins=256,
        title="Pixel Intensity Distribution",
        labels={"x": "Intensity", "count": "Pixel count"},
    )
    st.plotly_chart(fig, width="stretch")
    result = image

if result is not None:
    st.divider()
    st.subheader("Output Quality Metrics")
    metrics(image, result)
    download(result)

st.divider()
st.caption("VisionForge Pro | Classical Computer Vision & Image Processing Laboratory")
