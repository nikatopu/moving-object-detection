from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional

import cv2
import numpy as np


@dataclass
class Detection:
    frame_idx: int
    bbox: Tuple[int, int, int, int]
    cx: float
    cy: float


@dataclass
class Track:
    id: int
    detections: List[Detection] = field(default_factory=list)
    lost_frames: int = 0

    speeds: List[float] = field(default_factory=list)
    accelerations: List[float] = field(default_factory=list)
    jerks: List[float] = field(default_factory=list)
    jounces: List[float] = field(default_factory=list)

    speeds_m: List[float] = field(default_factory=list)
    acc_m: List[float] = field(default_factory=list)
    jerk_m: List[float] = field(default_factory=list)
    jounce_m: List[float] = field(default_factory=list)


class MultiObjectTracker:
    """
    STRICT MODE → use motion_mask & edges
    WEAK MODE   → motion_mask only (low threshold)
    ANY connected white region becomes an object
    """

    def __init__(
            self,
            backend,
            fps: float,
            pixel_to_meter: float = 1.0,
            min_area: int = 10,
            max_area: int = 99999999,
            max_track_distance: float = 50.0,
            max_lost: int = 10,
    ):
        self.backend = backend
        self.fps = fps
        self.dt = 1.0 / fps if fps > 0 else 1.0
        self.pixel_to_meter = pixel_to_meter

        self.min_area = min_area
        self.max_area = max_area

        self.max_track_distance = max_track_distance
        self.max_lost = max_lost

        self.tracks: Dict[int, Track] = {}
        self.next_id: int = 1
        self.prev_gray: Optional[np.ndarray] = None

    def _mask(self, gray_blur, prev_gray):
        diff = self.backend.diff_abs(gray_blur, prev_gray)
        diff_norm = self.backend.normalize_0_255(diff)
        motion = self.backend.threshold_binary(diff_norm, thresh=2)


        closed = self.backend.morph_close(motion, ksize=15, iterations=2)

        # After closing, we can use opening to remove any small noise
        # that might have been created or left over.
        opened = self.backend.morph_open(closed, ksize=5, iterations=1)

        return opened


    def update(self, frame_idx, frame_bgr):
        gray = self.backend.to_gray(frame_bgr)
        gray_blur = self.backend.gaussian_blur(gray, 5, 1.2)

        if self.prev_gray is None:
            self.prev_gray = gray_blur
            return frame_bgr

        # Try strict mode
        strict_mask = self._mask(gray_blur, self.prev_gray)

        # K = 20  # or make this configurable
        #
        # bboxes = self.backend.kmeans_cluster(strict_mask, K)
        # detections = []
        #
        # for (x, y, w, h) in bboxes:
        #     if w * h < self.min_area or w * h > self.max_area:
        #         continue
        #     cx = x + w / 2
        #     cy = y + h / 2
        #     detections.append(Detection(frame_idx, (x, y, w, h), cx, cy))

        contours = self.backend.find_contours(strict_mask)

        detections = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (self.min_area <= area <= self.max_area):
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            cx = x + w / 2
            cy = y + h / 2

            detections.append(Detection(frame_idx, (x, y, w, h), cx, cy))


        self._associate(detections)


        annotated = frame_bgr.copy()
        for track_id, track in self.tracks.items():

            if not track.detections or track.lost_frames > 0:
                continue

            det = track.detections[-1]

            self.backend.draw_bbox_and_label(
                annotated,
                det.bbox,
                f"ID {track_id}",
                color=(0, 255, 0),
                thickness=2,
            )

        self.prev_gray = gray_blur
        return annotated


    def _associate(self, detections: List[Detection]):
        """
        IMPROVEMENT: This is a more robust greedy association logic.
        It calculates all possible matches, sorts them by distance, and
        assigns the best ones first, ensuring no track or detection is
        matched more than once.
        """
        if not detections:
            for track in self.tracks.values():
                track.lost_frames += 1

        matches = []
        for i, det in enumerate(detections):
            best_tid = None
            best_dist = float("inf")
            for tid, track in self.tracks.items():
                if not track.detections:
                    continue
                last = track.detections[-1]
                dist = np.hypot(det.cx - last.cx, det.cy - last.cy)
                if dist < self.max_track_distance and dist < best_dist:
                    best_dist = dist
                    best_tid = tid
            if best_tid is not None:
                matches.append((best_dist, i, best_tid))

        matches.sort()

        matched_det_indices = set()
        matched_tids = set()

        for dist, det_idx, tid in matches:
            # If this detection or track is already part of a better match, skip
            if det_idx in matched_det_indices or tid in matched_tids:
                continue

            # This is a valid match, update the track
            det = detections[det_idx]
            tr = self.tracks[tid]
            self._append(tr, det)
            tr.lost_frames = 0

            # Mark as used for this frame
            matched_det_indices.add(det_idx)
            matched_tids.add(tid)

        # Create new tracks for unmatched detections
        unmatched_det_indices = set(range(len(detections))) - matched_det_indices
        for det_idx in unmatched_det_indices:
            det = detections[det_idx]
            new_tid = self.next_id
            self.next_id += 1
            tr = Track(id=new_tid)
            self._append(tr, det)
            self.tracks[new_tid] = tr

        # Update lost frames for tracks that were not matched
        unmatched_tids = set(self.tracks.keys()) - matched_tids
        for tid in unmatched_tids:
            if tid in self.tracks:
                self.tracks[tid].lost_frames += 1

        # Delete old tracks that have been lost for too long
        to_remove = []
        for tid, tr in self.tracks.items():
            if tr.lost_frames > self.max_lost:
                to_remove.append(tid)

        for tid in to_remove:
            del self.tracks[tid]

    def _append(self, track, det: Detection):
        track.detections.append(det)
        n = len(track.detections)
        if n == 1:
            return

        # kinematics
        p1 = np.array([det.cx, det.cy])
        p0 = np.array([track.detections[-2].cx, track.detections[-2].cy])
        ds = np.linalg.norm(p1 - p0)
        v = ds / self.dt

        track.speeds.append(v)
        track.speeds_m.append(v * self.pixel_to_meter)

        if len(track.speeds) >= 2:
            a = (track.speeds[-1] - track.speeds[-2]) / self.dt
            track.accelerations.append(a)
            track.acc_m.append(a * self.pixel_to_meter)

        if len(track.accelerations) >= 2:
            jerk = (track.accelerations[-1] - track.accelerations[-2]) / self.dt
            track.jerks.append(jerk)
            track.jerk_m.append(jerk * self.pixel_to_meter)

        if len(track.jerks) >= 2:
            jounce = (track.jerks[-1] - track.jerks[-2]) / self.dt
            track.jounces.append(jounce)
            track.jounce_m.append(jounce * self.pixel_to_meter)


    def get_active_object_count(self) -> int:
        return sum(1 for t in self.tracks.values() if t.detections and t.lost_frames == 0)

    def summarize_tracks(self):
        summary = {}
        for tid, tr in self.tracks.items():
            if not tr.detections:
                continue
            summary[tid] = {
                "num_points": len(tr.detections),
                "last_speed_px": tr.speeds[-1] if tr.speeds else 0.0,
                "last_acc_px": tr.accelerations[-1] if tr.accelerations else 0.0,
                "last_jerk_px": tr.jerks[-1] if tr.jerks else 0.0,
                "last_jounce_px": tr.jounces[-1] if tr.jounces else 0.0,
                "last_speed_m": tr.speeds_m[-1] if tr.speeds_m else 0.0,
                "last_acc_m": tr.acc_m[-1] if tr.acc_m else 0.0,
                "last_jerk_m": tr.jerk_m[-1] if tr.jerk_m else 0.0,
                "last_jounce_m": tr.jounce_m[-1] if tr.jounce_m else 0.0,
            }
        return summary