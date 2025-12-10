import cv2
import numpy as np


def to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert BGR frame (cv2 default) to grayscale uint8."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def normalize_0_255(img: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0, 255] uint8."""
    img_float = img.astype(np.float32)
    min_val = img_float.min()
    max_val = img_float.max()
    if max_val - min_val < 1e-6:
        return np.zeros_like(img, dtype=np.uint8)
    norm = (img_float - min_val) / (max_val - min_val)
    return (norm * 255).astype(np.uint8)


def gaussian_blur(img: np.ndarray, ksize: int = 5, sigma: float = 0.0) -> np.ndarray:
    """Gaussian blur using cv2."""
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)


def diff_abs(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """Absolute difference between two images."""
    return cv2.absdiff(img1, img2)


def edge_detect(img: np.ndarray, low_thresh: int = 50, high_thresh: int = 150) -> np.ndarray:
    """Canny edge detection."""
    return cv2.Canny(img, low_thresh, high_thresh)


def threshold_binary(img: np.ndarray, thresh: int = 25) -> np.ndarray:
    """Simple binary threshold."""
    _, binary = cv2.threshold(img, thresh, 255, cv2.THRESH_BINARY)
    return binary


def morph_open(img: np.ndarray, ksize: int = 3, iterations: int = 1) -> np.ndarray:
    """Opening (erosion + dilation) to remove noise."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel, iterations=iterations)


def morph_close(img: np.ndarray, ksize: int = 5, iterations: int = 1) -> np.ndarray:
    """Closing (dilation + erosion) to fill holes."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=iterations)


def find_contours(binary: np.ndarray):
    """Find contours in a binary mask."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def draw_bbox_and_label(
        frame: np.ndarray,
        bbox,
        label: str,
        color=(0, 255, 0),
        thickness: int = 2,
) -> None:
    """Draw rectangle + label on frame (in-place)."""
    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
    cv2.putText(
        frame,
        label,
        (x, max(0, y - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1,
        cv2.LINE_AA,
    )

def kmeans_cluster(mask: np.ndarray, K: int):
    """
    K-means clustering of white pixels in a binary mask.
    Uses OpenCV built-in cv2.kmeans.
    Returns a list of bounding boxes [(x,y,w,h), ...]
    """
    ys, xs = np.where(mask == 255)
    if len(xs) == 0:
        return []

    coords = np.float32(np.column_stack((xs, ys)))

    # criteria: stop after 10 iterations or after epsilon change < 1.0
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                10,
                1.0)

    compactness, labels, centers = cv2.kmeans(
        coords,
        K,
        None,
        criteria,
        10,
        cv2.KMEANS_PP_CENTERS
    )

    bboxes = []
    for k in range(K):
        pts = coords[labels.flatten() == k]
        if len(pts) == 0:
            continue
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        w, h = x_max - x_min, y_max - y_min
        bboxes.append((int(x_min), int(y_min), int(w), int(h)))

    return bboxes