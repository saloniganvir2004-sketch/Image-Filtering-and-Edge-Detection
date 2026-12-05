# VisionForge Pro
### Advanced Image Processing and Computer Vision Workbench

VisionForge Pro is an interactive computer vision application for image enhancement, edge detection, segmentation, frequency-domain analysis, denoising benchmarks, and multi-stage image processing.

## Features

- Image Enhancement: Gaussian, Mean, Median, Bilateral, CLAHE, Unsharp Mask, Non-Local Means, Laplacian and LoG.
- Edge Detection: Canny, Sobel, Prewitt and Roberts.
- Segmentation: Adaptive thresholding, morphology and connected components.
- Frequency Analysis: Fourier magnitude spectrum, low-pass and high-pass filtering.
- Denoising Benchmark: Quantitative comparison using MSE, PSNR and SSIM.
- Pipeline Studio: Sequential image-processing operations.
- Image Diagnostics: Image statistics, entropy and intensity histogram.
- PNG export of processed images.

## Screenshots

### Frequency Analysis
![Frequency Analysis](docs/screenshots/frequency-analysis.png)

### Image Diagnostics
![Image Diagnostics](docs/screenshots/image-diagnostics.png)

### Image Enhancement — LoG
![LoG Enhancement](docs/screenshots/enhancement-log.png)

### Image Enhancement — Non-Local Means
![Non-Local Means](docs/screenshots/enhancement-non-local-means.png)

### Canny Edge Detection
![Canny Edge Detection](docs/screenshots/edge-detection-canny.png)

### Segmentation and Morphology
![Segmentation](docs/screenshots/segmentation-morphology.png)

### Denoising Benchmark
![Denoising Benchmark](docs/screenshots/denoising-benchmark.png)

### Pipeline Studio
![Pipeline Studio](docs/screenshots/pipeline-studio.png)

## Technology Stack

Python, OpenCV, NumPy, scikit-image, Streamlit, Plotly, Pandas, Pillow and Pytest.

## Installation

```bash
git clone https://github.com/saloniganvir2004-sketch/Image-Filtering-and-Edge-Detection.git
cd Image-Filtering-and-Edge-Detection
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
