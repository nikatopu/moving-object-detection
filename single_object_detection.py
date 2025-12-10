from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional

import cv2
import numpy as np

@dataclass
class SingleKinematics:
    frame_indices: List[int] = field(default_factory=list)
    cx: List[float] = field(default_factory=list)
    cy: List[float] = field(default_factory=list)

    speeds: List[float] = field(default_factory=list)       # px/s
    accelerations: List[float] = field(default_factory=list)
    jerks: List[float] = field(default_factory=list)
    jounces: List[float] = field(default_factory=list)

    speeds_m: List[float] = field(default_factory=list)
    acc_m: List[float] = field(default_factory=list)
    jerk_m: List[float] = field(default_factory=list)
    jounce_m: List[float] = field(default_factory=list)


class SingleObjectTracker:
    """
    Tracks a SINGLE object.
    IMPORTANT CHANGE:
        Anything connected, even loosely, becomes one big blob.
        Largest contour = object.
    Includes strict mode + weak mode fallback.
    """

    def __init__(
            self,
            backend,
            fps: float,
            pixel_to_meter: float = 1.0,
    ):
        self.backend = backend
        self.fps = fps
        self.dt = 1.0 / fps if fps > 0 else 1.0
        self.pixel_to_meter = pixel_to_meter

        self.prev_gray: Optional[np.ndarray] = None
        self.kin = SingleKinematics()
        self.current_bbox: Optional[Tuple[int, int, int, int]] = None


    def _strict_detect(self, gray_blur, prev_gray):
        diff = self.backend.diff_abs(gray_blur, prev_gray)
        diff_norm = self.backend.normalize_0_255(diff)

        motion_mask = self.backend.threshold_binary(diff_norm, thresh=25)
        edges = self.backend.edge_detect(gray_blur, low_thresh=10, high_thresh=100)

        combined = np.bitwise_and(motion_mask, edges)
        combined = self.backend.morph_open(combined, ksize=3, iterations=1)
        combined = self.backend.morph_close(combined, ksize=5, iterations=1)

        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        best_cnt = max(contours, key=cv2.contourArea)
        return best_cnt


    def _weak_detect(self, gray_blur, prev_gray):
        """
        Weak mode:
        - lower thresholds
        - ignore edges
        - strong morphology
        - ALWAYS choose the largest connected component
        """
        diff = self.backend.diff_abs(gray_blur, prev_gray)
        diff_norm = self.backend.normalize_0_255(diff)

        # LOWER threshold heavily
        motion_mask = self.backend.threshold_binary(diff_norm, thresh=10)

        combined = motion_mask

        # Strong morphology to connect weak blobs
        combined = self.backend.morph_open(combined, ksize=3, iterations=2)
        combined = self.backend.morph_close(combined, ksize=7, iterations=2)

        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        best_cnt = max(contours, key=cv2.contourArea)
        return best_cnt


    def update(self, frame_idx: int, frame_bgr: np.ndarray) -> np.ndarray:
        gray = self.backend.to_gray(frame_bgr)
        gray_blur = self.backend.gaussian_blur(gray, ksize=7, sigma=1.5)

        if self.prev_gray is None:
            self.prev_gray = gray_blur
            return frame_bgr

        # Try strict detection
        cnt = self._strict_detect(gray_blur, self.prev_gray)

        # If strict fails → fallback to weak detection
        if cnt is None:
            cnt = self._weak_detect(gray_blur, self.prev_gray)

        annotated = frame_bgr.copy()

        if cnt is not None:
            x, y, w, h = cv2.boundingRect(cnt)
            cx = x + w / 2
            cy = y + h / 2

            self.current_bbox = (x, y, w, h)
            self._update_kinematics(frame_idx, cx, cy)

            # Draw tracking result
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 128, 255), 2)
            speed = self.kin.speeds[-1] if self.kin.speeds else 0.0
            speed_m = self.kin.speeds_m[-1] if self.kin.speeds_m else 0.0

            label = f"v={speed:.1f}px/s ({speed_m:.2f} m/s)"
            cv2.putText(annotated, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 128, 255), 1)

        self.prev_gray = gray_blur
        return annotated


    def _update_kinematics(self, frame_idx: int, cx: float, cy: float):
        self.kin.frame_indices.append(frame_idx)
        self.kin.cx.append(cx)
        self.kin.cy.append(cy)

        n = len(self.kin.cx)
        if n == 1:
            return

        p_curr = np.array([cx, cy], dtype=np.float32)
        p_prev = np.array([self.kin.cx[-2], self.kin.cy[-2]], dtype=np.float32)

        ds = float(np.linalg.norm(p_curr - p_prev))
        v = ds / self.dt

        self.kin.speeds.append(v)
        self.kin.speeds_m.append(v * self.pixel_to_meter)

        if len(self.kin.speeds) >= 2:
            a = (self.kin.speeds[-1] - self.kin.speeds[-2]) / self.dt
            self.kin.accelerations.append(a)
            self.kin.acc_m.append(a * self.pixel_to_meter)

        if len(self.kin.accelerations) >= 2:
            jerk = (self.kin.accelerations[-1] - self.kin.accelerations[-2]) / self.dt
            self.kin.jerks.append(jerk)
            self.kin.jerk_m.append(jerk * self.pixel_to_meter)

        if len(self.kin.jerks) >= 2:
            jounce = (self.kin.jerks[-1] - self.kin.jerks[-2]) / self.dt
            self.kin.jounces.append(jounce)
            self.kin.jounce_m.append(jounce * self.pixel_to_meter)


    def summarize(self) -> Dict[str, Any]:
        return {
            "num_points": len(self.kin.cx),
            "last_speed_px": self.kin.speeds[-1] if self.kin.speeds else 0.0,
            "last_acc_px": self.kin.accelerations[-1] if self.kin.accelerations else 0.0,
            "last_jerk_px": self.kin.jerks[-1] if self.kin.jerks else 0.0,
            "last_jounce_px": self.kin.jounces[-1] if self.kin.jounces else 0.0,
            "last_speed_m": self.kin.speeds_m[-1] if self.kin.speeds_m else 0.0,
            "last_acc_m": self.kin.acc_m[-1] if self.kin.acc_m else 0.0,
            "last_jerk_m": self.kin.jerk_m[-1] if self.kin.jerk_m else 0.0,
            "last_jounce_m": self.kin.jounce_m[-1] if self.kin.jounce_m else 0.0,
        }
