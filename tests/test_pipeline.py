import numpy as np
import pytest
from src.pipeline import run_pipeline
from src.processing import (
    apply_filter, detect_edges, morphology,
    adaptive_threshold, image_diagnostics,
    image_metrics, benchmark_denoisers
)

@pytest.fixture
def sample():
    return np.random.default_rng(42).integers(0, 256, (128, 128, 3), dtype=np.uint8)

def test_advanced_filters(sample):
    for method in ["CLAHE", "Unsharp Mask", "Gaussian", "Median", "Bilateral"]:
        result = apply_filter(sample, method)
        assert result.shape == sample.shape

def test_edge_detection(sample):
    for method in ["Sobel", "Prewitt", "Roberts", "Canny"]:
        assert detect_edges(sample, method).shape == sample.shape[:2]

def test_threshold_and_morphology(sample):
    assert adaptive_threshold(sample).shape == sample.shape[:2]
    assert morphology(sample, "Opening").shape == sample.shape[:2]

def test_image_diagnostics(sample):
    assert image_diagnostics(sample)["Width"] == 128

def test_image_metrics(sample):
    scores = image_metrics(sample, sample)
    assert scores["MSE"] == 0
    assert scores["SSIM"] == pytest.approx(1.0)

def test_pipeline(sample):
    result = run_pipeline(sample, [
        {"operation": "Filter", "params": {"method": "Gaussian"}},
        {"operation": "Edge Detection", "params": {"method": "Canny"}}
    ])
    assert result.shape == sample.shape[:2]

def test_denoising_benchmark(sample):
    noisy = sample.copy()
    rows, outputs = benchmark_denoisers(sample, noisy)
    assert len(rows) == 5
    assert len(outputs) == 5
