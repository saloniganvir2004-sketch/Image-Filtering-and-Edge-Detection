from src.processing import apply_filter, detect_edges, equalize_histogram, fft_filter, morphology

def run_pipeline(image, stages):
    result = image.copy()
    for stage in stages:
        operation = stage["operation"]
        params = stage.get("params", {})
        if operation == "Filter":
            result = apply_filter(result, params["method"], params.get("kernel_size", 5))
        elif operation == "Edge Detection":
            result = detect_edges(result, params.get("method", "Canny"))
        elif operation == "Histogram Equalisation":
            result = equalize_histogram(result)
        elif operation == "FFT":
            result = fft_filter(result, params.get("radius", 30), params.get("mode", "Low-pass"))
        elif operation == "Morphology":
            result = morphology(result, params.get("method", "Opening"), params.get("kernel_size", 5))
        else:
            raise ValueError(f"Unknown pipeline operation: {operation}")
    return result
