import math

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

cv2.setNumThreads(1)
FEATURES = ("exg", "sobel", "local_std", "gabor", "saturation", "green_red", "entropy")
GRAY = (0.299, 0.587, 0.114)
EPS = 1e-6
ANGLES = (0, 45, 90, 135)
WAVELENGTHS = (4, 8)
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype="float32")
SOBEL_Y = SOBEL_X.T.copy()
BORDER = cv2.BORDER_REFLECT_101
FORMULAS = {
    "exg": "2G - R - B",
    "sobel": "hypot(correlate(Y, Sobel X), correlate(Y, Sobel Y))",
    "local_std": "sqrt(max(box(Y^2) - box(Y)^2, 0))",
    "gabor": "mean(hypot(real response, imaginary response)) across four orientations and two wavelengths",
    "saturation": "(max(R,G,B) - min(R,G,B)) / (max(R,G,B) + epsilon)",
    "green_red": "(G-R) / (G+R+epsilon)",
    "entropy": "-sum(p * log2(p)) over fixed grayscale bins",
}


def gabor_kernels():
    kernels = []
    for wavelength in WAVELENGTHS:
        sigma = 0.56 * wavelength
        radius = round(3 * sigma)
        y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
        for angle in ANGLES:
            theta = math.radians(angle)
            u = x * math.cos(theta) + y * math.sin(theta)
            v = -x * math.sin(theta) + y * math.cos(theta)
            envelope = np.exp(-(u**2 + (0.5 * v)**2) / (2 * sigma**2))
            phase = 2 * math.pi * u / wavelength
            kernels.append(tuple(
                (envelope * periodic(phase)).astype("float32")
                for periodic in (np.cos, np.sin)
            ))
    return tuple(kernels)


GABOR_KERNELS = gabor_kernels()


def correlate(gray, kernel):
    return cv2.filter2D(gray, cv2.CV_32F, kernel, borderType=BORDER)


def gabor_responses(gray):
    return np.stack([
        np.hypot(correlate(gray, real), correlate(gray, imag))
        for real, imag in GABOR_KERNELS
    ]).reshape(2, 4, *gray.shape)


def box(image):
    return cv2.boxFilter(image, cv2.CV_64F, (5, 5), borderType=BORDER)


def quantize(gray):
    return np.clip((16 * gray).astype("int32"), 0, 15).astype("uint8")


def entropy(gray):
    bins = quantize(gray)[..., None]
    masks = (bins == np.arange(16)).astype("float32")
    probabilities = cv2.boxFilter(masks, cv2.CV_32F, (5, 5), borderType=BORDER)
    return np.sum(-probabilities * np.log2(np.maximum(probabilities, EPS)), axis=-1)


def extract(raw, features=FEATURES, orientation=False):
    """Return one normalized RGB tile, requested unscaled maps, and optional Gabor details."""
    rgb = raw.astype("float32") / np.float32(255)
    maps = {}
    if not features and not orientation:
        return rgb, maps, None
    r, g, b = np.moveaxis(rgb, -1, 0)
    gray = sum(channel * weight for channel, weight in zip((r, g, b), GRAY))
    gabor = gabor_responses(gray) if orientation or "gabor" in features else None
    for name in features:
        if name == "exg":
            maps[name] = 2 * g - r - b
        elif name == "sobel":
            maps[name] = np.hypot(correlate(gray, SOBEL_X), correlate(gray, SOBEL_Y))
        elif name == "local_std":
            gray64 = gray.astype("float64")
            maps[name] = np.sqrt(np.maximum(box(gray64**2) - box(gray64)**2, 0)).astype("float32")
        elif name == "gabor":
            maps[name] = gabor.mean(axis=(0, 1))
        elif name == "saturation":
            high = rgb.max(axis=-1)
            maps[name] = (high - rgb.min(axis=-1)) / (high + EPS)
        elif name == "green_red":
            maps[name] = (g - r) / (g + r + EPS)
        elif name == "entropy":
            maps[name] = entropy(gray)
        else:
            raise ValueError(f"Unknown feature {name}")
    return rgb, maps, gabor if orientation else None


def transform(raw, config):
    names = config["channel_order"][3:]
    rgb, maps, _ = extract(raw, names)
    standardized = [
        (maps[name] - config["standardization"][name]["mean"])
        / config["standardization"][name]["std"]
        for name in names
    ]
    return np.dstack([rgb, *standardized]).astype("float32", copy=False)


def preprocessing(names, statistics, labels):
    return {
        "input_shape": [64, 64, 3 + len(names)],
        "input_dtype": "float32",
        "raw_input": "64×64 RGB uint8, row-major HWC",
        "rgb_divisor": 255,
        "channel_order": ["R", "G", "B", *names],
        "labels": list(labels),
        "grayscale_weights": list(GRAY),
        "epsilon": EPS,
        "padding": "reflect101, excluding the edge pixel",
        "operation": "cross-correlation",
        "formulas": {name: FORMULAS[name] for name in names},
        "standardization": {name: statistics[name] for name in names},
        "sobel_kernels": [SOBEL_X.tolist(), SOBEL_Y.tolist()],
        "window_size": 5,
        "entropy_bins": 16,
        "gabor": {
            "angles": ANGLES, "wavelengths": WAVELENGTHS,
            "sigma_multiplier": 0.56, "aspect_ratio": 0.5,
            "pairs": [[real.tolist(), imag.tolist()] for real, imag in GABOR_KERNELS]
            if "gabor" in names else [],
        },
    }


def summary(values):
    flat = np.asarray(values).ravel()
    p10, median, p90 = np.quantile(flat, [0.1, 0.5, 0.9])
    return np.array([flat.mean(), flat.std(), median, p10, p90], dtype="float32")


def histogram(values, edges):
    counts = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)[0]
    return counts / values.size


def extra_descriptors(rgb, gabor, names=("HOG", "LBP", "GLCM", "Gabor directions")):
    gray = rgb @ np.asarray(GRAY, dtype="float32")
    result = {}
    for name in names:
        if name == "HOG":
            result[name] = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
        elif name == "LBP":
            gray8 = np.clip(np.rint(gray * 255), 0, 255).astype("uint8")
            lbp = local_binary_pattern(gray8, 8, 1, method="uniform")
            result[name] = np.bincount(lbp.ravel().astype("int32"), minlength=10) / gray.size
        elif name == "GLCM":
            glcm = graycomatrix(
                quantize(gray), [1], np.deg2rad(ANGLES), levels=16, symmetric=True, normed=True
            )
            properties = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
            result[name] = np.concatenate([graycoprops(glcm, prop).ravel() for prop in properties])
        elif name == "Gabor directions":
            result[name] = np.concatenate([summary(x) for x in gabor.reshape(-1, *gray.shape)])
        else:
            raise ValueError(f"Unknown descriptor {name}")
    return result
