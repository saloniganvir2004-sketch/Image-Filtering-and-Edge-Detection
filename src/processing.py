import cv2
import numpy as np
from skimage.metrics import structural_similarity


def validate_image(image):
    if image is None or image.size == 0:
        raise ValueError("Invalid or empty image.")
    return image


def to_gray(image):
    validate_image(image)
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def apply_filter(image, method, kernel_size=5):
    validate_image(image)
    kernel_size = max(3, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1

    if method == "Mean":
        return cv2.blur(image, (kernel_size, kernel_size))
    if method == "Gaussian":
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    if method == "Median":
        return cv2.medianBlur(image, kernel_size)
    if method == "Bilateral":
        return cv2.bilateralFilter(image, kernel_size, 75, 75)
    if method == "CLAHE":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        if image.ndim == 2:
            return clahe.apply(image)
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if method == "Unsharp Mask":
        blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        return cv2.addWeighted(image, 1.5, blurred, -0.5, 0)
    if method == "Non-Local Means":
        if image.ndim == 3:
            return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
        return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
    if method == "Laplacian":
        response = cv2.Laplacian(to_gray(image), cv2.CV_64F)
        return cv2.normalize(np.abs(response), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if method == "LoG":
        gray = to_gray(image)
        blurred = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
        response = cv2.Laplacian(blurred, cv2.CV_64F)
        return cv2.normalize(np.abs(response), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    raise ValueError(f"Unknown filter: {method}")


def add_noise(image, noise_type="Gaussian", strength=20):
    validate_image(image)
    rng = np.random.default_rng(42)
    source = image.astype(np.float32)

    if noise_type == "Gaussian":
        result = source + rng.normal(0, strength, source.shape)
    elif noise_type == "Salt & Pepper":
        result = source.copy()
        mask = rng.random(source.shape[:2])
        result[mask < 0.02] = 0
        result[mask > 0.98] = 255
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

    return np.clip(result, 0, 255).astype(np.uint8)


def detect_edges(image, method="Canny", low_threshold=100, high_threshold=200):
    gray = to_gray(image)

    if method == "Sobel":
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        return cv2.convertScaleAbs(cv2.magnitude(gx, gy))
    if method == "Prewitt":
        px = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
        gx = cv2.filter2D(gray, cv2.CV_32F, px)
        gy = cv2.filter2D(gray, cv2.CV_32F, px.T)
        return cv2.convertScaleAbs(cv2.magnitude(gx, gy))
    if method == "Roberts":
        rx = np.array([[1, 0], [0, -1]], dtype=np.float32)
        ry = np.array([[0, 1], [-1, 0]], dtype=np.float32)
        gx = cv2.filter2D(gray, cv2.CV_32F, rx)
        gy = cv2.filter2D(gray, cv2.CV_32F, ry)
        return cv2.convertScaleAbs(cv2.magnitude(gx, gy))
    if method == "Canny":
        return cv2.Canny(gray, low_threshold, high_threshold)

    raise ValueError(f"Unknown edge detector: {method}")


def equalize_histogram(image):
    return cv2.equalizeHist(to_gray(image))


def fft_filter(image, radius=30, mode="Low-pass"):
    gray = to_gray(image).astype(np.float32)
    rows, cols = gray.shape
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    cy, cx = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    mask = ((x - cx) ** 2 + (y - cy) ** 2) <= radius ** 2

    if mode == "High-pass":
        mask = ~mask

    restored = np.fft.ifft2(np.fft.ifftshift(spectrum * mask)).real
    return cv2.normalize(restored, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def image_metrics(reference, processed):
    reference = to_gray(reference)
    processed = to_gray(processed)

    if reference.shape != processed.shape:
        processed = cv2.resize(processed, (reference.shape[1], reference.shape[0]))

    mse = float(np.mean((reference.astype(float) - processed.astype(float)) ** 2))
    psnr = float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse))
    ssim = float(structural_similarity(reference, processed, data_range=255))

    return {"MSE": mse, "PSNR": psnr, "SSIM": ssim}


def morphology(image, method="Opening", kernel_size=5):
    gray = to_gray(image)
    size = max(1, int(kernel_size))
    if size % 2 == 0:
        size += 1

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    operations = {
        "Opening": cv2.MORPH_OPEN,
        "Closing": cv2.MORPH_CLOSE,
        "Gradient": cv2.MORPH_GRADIENT,
        "Top-hat": cv2.MORPH_TOPHAT,
        "Black-hat": cv2.MORPH_BLACKHAT,
    }
    if method not in operations:
        raise ValueError(f"Unknown morphology operation: {method}")

    return cv2.morphologyEx(gray, operations[method], kernel)


def adaptive_threshold(image, method="Gaussian", block_size=11, constant=2):
    gray = to_gray(image)
    block_size = max(3, int(block_size))
    if block_size % 2 == 0:
        block_size += 1

    threshold_method = (
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        if method == "Gaussian"
        else cv2.ADAPTIVE_THRESH_MEAN_C
    )
    return cv2.adaptiveThreshold(
        gray, 255, threshold_method, cv2.THRESH_BINARY,
        block_size, int(constant)
    )


def image_diagnostics(image):
    gray = to_gray(image)
    histogram = np.histogram(gray, bins=256, range=(0, 256))[0]
    probabilities = histogram / gray.size
    probabilities = probabilities[probabilities > 0]
    entropy = float(-np.sum(probabilities * np.log2(probabilities)))

    return {
        "Width": int(image.shape[1]),
        "Height": int(image.shape[0]),
        "Channels": int(1 if image.ndim == 2 else image.shape[2]),
        "Mean Intensity": float(np.mean(gray)),
        "Standard Deviation": float(np.std(gray)),
        "Entropy": entropy,
    }


def connected_components(image, min_area=20):
    gray = to_gray(image)
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    result = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    components = []

    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < min_area:
            continue
        components.append({
            "Label": int(index),
            "X": int(x),
            "Y": int(y),
            "Width": int(width),
            "Height": int(height),
            "Area": int(area),
            "Centroid": tuple(centroids[index].tolist()),
        })
        cv2.rectangle(result, (x, y), (x + width, y + height), (255, 0, 0), 2)

    return result, components


def benchmark_denoisers(reference, noisy):
    validate_image(reference)
    validate_image(noisy)

    outputs = {
        "Gaussian": cv2.GaussianBlur(noisy, (5, 5), 0),
        "Median": cv2.medianBlur(noisy, 5),
        "Bilateral": cv2.bilateralFilter(noisy, 5, 75, 75),
        "Non-local Means": (
            cv2.fastNlMeansDenoisingColored(noisy, None, 10, 10, 7, 21)
            if noisy.ndim == 3
            else cv2.fastNlMeansDenoising(noisy, None, 10, 7, 21)
        ),
        "Gaussian + Median": cv2.medianBlur(
            cv2.GaussianBlur(noisy, (5, 5), 0), 5
        ),
    }

    rows = [
        {"Method": name, **image_metrics(reference, output)}
        for name, output in outputs.items()
    ]
    return rows, outputs
