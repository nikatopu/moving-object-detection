import argparse
import os

import cv2
import numpy as np
from tqdm import tqdm

import helpers_cv2
import helpers_numpy
from multi_object_detection import MultiObjectTracker
from single_object_detection import SingleObjectTracker


def process_video(
        input_path: str,
        output_path: str,
        mode: str = "multi",           # "single" or "multi"
        use_cv2_backend: bool = True,  # True => helpers_cv2, False => helpers_numpy
        pixel_to_meter: float = 0.01,  # example: 1 pixel = 0.01 m (tune this per video)
        min_area: int = 10,
        max_area: int = 999999,
):
    """
    Process one video file and write:
      - main annotated video (output_path)
      - blurred grayscale video
      - diff-normalized motion video
      - motion mask video
      - combined (motion & edges) mask video

    pixel_to_meter: you should set this based on known scene dimensions.
    For example, if you know the ground width in meters and pixels, then:
        pixel_to_meter = real_width_m / width_in_pixels
    """
    backend = helpers_cv2 if use_cv2_backend else helpers_numpy

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0  # fallback

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Prepare output directory
    out_dir = os.path.dirname(output_path) or "."
    os.makedirs(out_dir, exist_ok=True)

    # Base name for extra debug videos
    base_name = os.path.splitext(os.path.basename(output_path))[0]

    # Main annotated video
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_main = cv2.VideoWriter(output_path, fourcc, fps, (width, height), isColor=True)

    # Debug / intermediate videos (grayscale)
    blurred_path = os.path.join(out_dir, f"{base_name}_blurred.mp4")
    diff_path = os.path.join(out_dir, f"{base_name}_diff_norm.mp4")
    motion_path = os.path.join(out_dir, f"{base_name}_motion_mask.mp4")
    combined_path = os.path.join(out_dir, f"{base_name}_combined_mask.mp4")

    out_blur = cv2.VideoWriter(blurred_path, fourcc, fps, (width, height), isColor=False)
    out_diff = cv2.VideoWriter(diff_path, fourcc, fps, (width, height), isColor=False)
    out_motion = cv2.VideoWriter(motion_path, fourcc, fps, (width, height), isColor=False)
    out_combined = cv2.VideoWriter(combined_path, fourcc, fps, (width, height), isColor=False)

    # Set up tracker
    if mode == "multi":
        tracker = MultiObjectTracker(
            backend=backend,
            fps=fps,
            pixel_to_meter=pixel_to_meter,
            min_area=min_area,
            max_area=max_area,
        )
    else:
        tracker = SingleObjectTracker(
            backend=backend,
            fps=fps,
            pixel_to_meter=pixel_to_meter,
        )

    pbar = tqdm(total=frame_count if frame_count > 0 else None, desc="Processing frames")

    frame_idx = 0
    prev_gray_debug = None  # for debug videos (independent from tracker internals)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = backend.to_gray(frame)
        gray_blur = backend.gaussian_blur(gray, ksize=7, sigma=1.5)

        if prev_gray_debug is None:
            # First frame: no motion yet
            diff_norm = np.zeros_like(gray_blur, dtype=np.uint8)
            motion_mask = np.zeros_like(gray_blur, dtype=np.uint8)
            combined = np.zeros_like(gray_blur, dtype=np.uint8)
        else:
            diff = backend.diff_abs(gray_blur, prev_gray_debug)
            diff_norm = backend.normalize_0_255(diff)

            motion_mask = backend.threshold_binary(diff_norm, thresh=25)
            edges = backend.edge_detect(gray_blur, low_thresh=10, high_thresh=100)
            combined = np.bitwise_and(motion_mask, edges)

        # Write debug frames (all single-channel)
        out_blur.write(gray_blur)
        out_diff.write(diff_norm)
        out_motion.write(motion_mask)
        out_combined.write(combined)

        prev_gray_debug = gray_blur


        if mode == "multi":
            annotated = tracker.update(frame_idx, frame)
            # Count objects per frame
            count = tracker.get_active_object_count()
            cv2.putText(
                annotated,
                f"Objects: {count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            annotated = tracker.update(frame_idx, frame)

        out_main.write(annotated)
        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()

    # Release all writers
    out_main.release()
    out_blur.release()
    out_diff.release()
    out_motion.release()
    out_combined.release()

    # Print summary info
    print(f"\nFinished: {input_path}")
    print(f"Saved annotated video to: {output_path}")
    print(f"Saved blurred video to: {blurred_path}")
    print(f"Saved diff-normalized video to: {diff_path}")
    print(f"Saved motion mask video to: {motion_path}")
    print(f"Saved combined mask video to: {combined_path}")

    if mode == "multi":
        summary = tracker.summarize_tracks()
        for tid, info in summary.items():
            print(f"Track {tid}:")
            print(f"  points          : {info['num_points']}")
            print(f"  speed   (px/s)  : {info['last_speed_px']:.3f}")
            print(f"  accel   (px/s^2): {info['last_acc_px']:.3f}")
            print(f"  jerk    (px/s^3): {info['last_jerk_px']:.3f}")
            print(f"  jounce  (px/s^4): {info['last_jounce_px']:.3f}")
            print(f"  speed   (m/s)   : {info['last_speed_m']:.3f}")
            print(f"  accel   (m/s^2) : {info['last_acc_m']:.3f}")
            print(f"  jerk    (m/s^3) : {info['last_jerk_m']:.3f}")
            print(f"  jounce  (m/s^4) : {info['last_jounce_m']:.3f}")
    else:
        summary = tracker.summarize()
        print("Single object summary:")
        print(f"  points          : {summary['num_points']}")
        print(f"  speed   (px/s)  : {summary['last_speed_px']:.3f}")
        print(f"  accel   (px/s^2): {summary['last_acc_px']:.3f}")
        print(f"  jerk    (px/s^3): {summary['last_jerk_px']:.3f}")
        print(f"  jounce  (px/s^4): {summary['last_jounce_px']:.3f}")
        print(f"  speed   (m/s)   : {summary['last_speed_m']:.3f}")
        print(f"  accel   (m/s^2) : {summary['last_acc_m']:.3f}")
        print(f"  jerk    (m/s^3) : {summary['last_jerk_m']:.3f}")
        print(f"  jounce  (m/s^4) : {summary['last_jounce_m']:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Object tracking CP project")
    parser.add_argument(
        "--input",
        type=str,
        default="in/input.mp4",
        help="Input video path (e.g. in/mandarins.mp4)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="out/output.mp4",
        help="Output annotated video path",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["single", "multi"],
        default="multi",
        help="Tracking mode: single or multi object",
    )
    parser.add_argument(
        "--use_cv2",
        action="store_true",
        help="Use cv2 helper backend instead of numpy-only backend",
    )
    parser.add_argument(
        "--pixel_to_meter",
        type=float,
        default=0.01,
        help="Conversion factor: meters per pixel",
    )
    parser.add_argument(
        "--min_area",
        type=int,
        default=15000,
        help="Minimum contour area to be considered an object",
    )
    parser.add_argument(
        "--max_area",
        type=int,
        default=900000,
        help="Maximum contour area to be considered an object",
    )

    args = parser.parse_args()

    process_video(
        input_path=args.input,
        output_path=args.output,
        mode=args.mode,
        use_cv2_backend=args.use_cv2,
        pixel_to_meter=args.pixel_to_meter,
        min_area=args.min_area,
        max_area=args.max_area,
    )


if __name__ == "__main__":
    main()

# Usage examples:
#   python main.py --input in/paper-rolling.mp4 --output out/result.mp4 --mode single --use_cv2
#   python main.py --input in/toy-car-moving.mp4 --output out/result.mp4 --mode single --use_cv2
#   python main.py --input in/mandarins-low-quality.mp4 --output out/result.mp4 --mode multi --use_cv2
#   python main.py --input in/mandarins-v1.mp4 --output out/mandarins-v1.mp4 --mode multi --use_cv2


#    --input                    (Location of the video we are processing)
#    --output                   (Where to store the result videos with .mp4)
#    --mode                     (single or multi, are we tracking multiple objects or a singular one)
#    --use_cv2                  (Are we using cv2 or numpy, default is cv2)
#    --pixel_to_meter           (Float number of pixels to meters)
#    --min_area/--max_area      (Minimum and maximum areas of contours to be considered an object)