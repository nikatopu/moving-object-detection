import numpy as np


def to_gray(frame: np.ndarray) -> np.ndarray:
    """
    Convert BGR frame (as given by cv2) to grayscale using numpy only.
    Uses standard luminance formula and returns uint8.
    """
    b = frame[:, :, 0].astype(np.float32)
    g = frame[:, :, 1].astype(np.float32)
    r = frame[:, :, 2].astype(np.float32)
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    return np.clip(gray, 0, 255).astype(np.uint8)


def normalize_0_255(img: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0, 255] uint8 using numpy only."""
    img_float = img.astype(np.float32)
    min_val = img_float.min()
    max_val = img_float.max()
    if max_val - min_val < 1e-6:
        return np.zeros_like(img, dtype=np.uint8)
    norm = (img_float - min_val) / (max_val - min_val)
    return (norm * 255).astype(np.uint8)


def _gaussian_kernel(ksize: int, sigma: float) -> np.ndarray:
    """Create 2D Gaussian kernel."""
    if ksize % 2 == 0:
        ksize += 1
    ax = np.arange(-ksize // 2 + 1.0, ksize // 2 + 1.0)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()
    return kernel.astype(np.float32)


def _convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Naive 2D convolution with zero padding, numpy only."""
    ih, iw = image.shape
    kh, kw = kernel.shape
    pad_h = kh // 2
    pad_w = kw // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
    out = np.zeros_like(image, dtype=np.float32)

    for y in range(ih):
        for x in range(iw):
            window = padded[y : y + kh, x : x + kw]
            out[y, x] = np.sum(window * kernel)

    return out


def gaussian_blur(img: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Gaussian blur implemented with numpy convolution."""
    if sigma <= 0:
        sigma = 1.0
    kernel = _gaussian_kernel(ksize, sigma)
    blurred = _convolve2d(img.astype(np.float32), kernel)
    return np.clip(blurred, 0, 255).astype(np.uint8)


def diff_abs(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """Absolute difference between two images, numpy-only."""
    return np.abs(img1.astype(np.int16) - img2.astype(np.int16)).astype(np.uint8)


def edge_detect(img: np.ndarray, low_thresh: int = 50, high_thresh: int = 150) -> np.ndarray:
    """
    Simple Sobel-based edge detection using numpy only.
    Ignores high_thresh, only uses low_thresh on gradient magnitude.
    """
    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1],
                        [0,  0,  0],
                        [1,  2,  1]], dtype=np.float32)

    gx = _convolve2d(img.astype(np.float32), sobel_x)
    gy = _convolve2d(img.astype(np.float32), sobel_y)
    mag = np.sqrt(gx**2 + gy**2)
    mag = mag / (mag.max() + 1e-6) * 255.0
    mag_u8 = mag.astype(np.uint8)
    edges = (mag_u8 > low_thresh).astype(np.uint8) * 255
    return edges


def threshold_binary(img: np.ndarray, thresh: int = 25) -> np.ndarray:
    """Simple binary threshold using numpy only."""
    return (img > thresh).astype(np.uint8) * 255


def morph_open(img: np.ndarray, ksize: int = 3, iterations: int = 1) -> np.ndarray:
    """
    Very simple opening using erosion + dilation approximations via min/max filter.
    ksize must be odd. Repeated iterations are just repeated operations.
    """
    result = img.copy()
    for _ in range(iterations):
        result = _erode(result, ksize)
        result = _dilate(result, ksize)
    return result


def morph_close(img: np.ndarray, ksize: int = 5, iterations: int = 1) -> np.ndarray:
    """Closing = dilation followed by erosion."""
    result = img.copy()
    for _ in range(iterations):
        result = _dilate(result, ksize)
        result = _erode(result, ksize)
    return result


def _erode(img: np.ndarray, ksize: int) -> np.ndarray:
    if ksize % 2 == 0:
        ksize += 1
    pad = ksize // 2
    padded = np.pad(img, ((pad, pad), (pad, pad)), mode="edge")
    out = np.zeros_like(img)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            window = padded[y : y + ksize, x : x + ksize]
            out[y, x] = window.min()
    return out


def _dilate(img: np.ndarray, ksize: int) -> np.ndarray:
    if ksize % 2 == 0:
        ksize += 1
    pad = ksize // 2
    padded = np.pad(img, ((pad, pad), (pad, pad)), mode="edge")
    out = np.zeros_like(img)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            window = padded[y : y + ksize, x : x + ksize]
            out[y, x] = window.max()
    return out

def find_contours(binary: np.ndarray):
    """
    Very simple contour finder using NumPy only.
    Expects a binary image (0 or 255).
    Returns: list of contours, each contour is (N,1,2) like cv2.findContours.
    """

    img = (binary > 0).astype(np.uint8)
    h, w = img.shape

    visited = np.zeros_like(img, dtype=bool)
    contours = []

    # 8-neighborhood (clockwise)
    neighbors = [(-1, 0), (-1, 1), (0, 1), (1, 1),
                 (1, 0), (1, -1), (0, -1), (-1, -1)]

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            # Start contour only if pixel is foreground and left pixel is background (border condition)
            if img[y, x] == 1 and img[y, x - 1] == 0 and not visited[y, x]:

                contour = []
                cy, cx = y, x
                visited[cy, cx] = True
                contour.append([cx, cy])

                # Search start: look to the left neighbor direction (index 6)
                prev_dir = 6
                done = False

                while not done:
                    # start from previous direction - 2 (turn left relative to last step)
                    start_dir = (prev_dir + 6) % 8
                    found = False

                    for i in range(8):
                        idx = (start_dir + i) % 8
                        dy, dx = neighbors[idx]
                        ny, nx = cy + dy, cx + dx

                        if 0 <= ny < h and 0 <= nx < w and img[ny, nx] == 1:
                            cy, cx = ny, nx
                            visited[cy, cx] = True
                            contour.append([cx, cy])
                            prev_dir = idx
                            found = True
                            break

                    if not found:
                        # Isolated pixel or broken contour
                        break

                    if cx == x and cy == y:
                        # back to start pixel
                        done = True

                if len(contour) >= 3:
                    contours.append(np.array(contour, dtype=np.int32).reshape(-1, 1, 2))

    return contours

def kmeans_cluster(mask: np.ndarray, K: int, max_iters=10):
    """
    Handmade K-means clustering of white pixels in a binary mask.
    """
    ys, xs = np.where(mask == 255)
    if len(xs) == 0:
        return []

    data = np.column_stack((xs, ys)).astype(np.float32)
    N = len(data)

    # Randomly choose K initial centers from data
    indices = np.random.choice(N, K, replace=False)
    centers = data[indices]

    for _ in range(max_iters):
        # Compute squared Euclidean distances to each center
        dists = np.zeros((N, K), dtype=np.float32)
        for k in range(K):
            diff = data - centers[k]
            dists[:, k] = np.sum(diff * diff, axis=1)

        # Assign to nearest center
        labels = np.argmin(dists, axis=1)

        # Recompute centers
        new_centers = np.zeros_like(centers)
        for k in range(K):
            pts = data[labels == k]
            if len(pts) > 0:
                new_centers[k] = pts.mean(axis=0)
            else:
                new_centers[k] = centers[k]

        # Convergence check
        if np.allclose(new_centers, centers):
            break

        centers = new_centers

    # Build bounding boxes
    bboxes = []
    for k in range(K):
        pts = data[labels == k]
        if len(pts) == 0:
            continue
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        w = x_max - x_min
        h = y_max - y_min
        bboxes.append((int(x_min), int(y_min), int(w), int(h)))

    return bboxes
