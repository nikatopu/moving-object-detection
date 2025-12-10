# Motion Detection & Kinematics Tracker

This project implements computer vision algorithms to detect moving objects in video feeds and calculate their kinematic properties (Velocity, Acceleration, Jerk, and Jounce).

It features a unique **dual-backend architecture**:
1.  **OpenCV Backend:** Standard, fast implementation for real-time processing.
2.  **Pure NumPy Backend:** An educational implementation where convolutions, gaussian blurs, and edge detection are calculated manually using matrix operations (no OpenCV algorithms used), ideal for understanding the math behind the vision.

## 🚀 Features

*   **Multi-Mode Tracking:**
    *   **Single Object:** Focuses on the largest moving object with strict filtering.
    *   **Multi Object:** Tracks multiple entities simultaneously with ID assignment and recovery.
*   **Advanced Kinematics:** Calculates speed, acceleration, jerk (change in acceleration), and jounce (change in jerk) for every tracked object.
*   **Dual Backends:** Switch between `cv2` (optimized) and `numpy` (educational/manual) implementations via CLI flags.
*   **Debug Exports:** Automatically generates intermediate visualization videos (Grayscale, Difference Mask, Motion Mask).
*   **Simplified Demo:** Includes a lightweight script (`simple_demo.py`) for quick presentations.

## 📦 Installation

This project requires **Python 3.8+**.

1.  Clone the repository:

2.  Install dependencies:

## 🛠 Usage

### 1. Main Tracker (Full Features)
Run the main script to process a video.

**Basic Multi-Object Tracking (Recommended):**
```bash
python main.py --input videos/input.mp4 --output results/output.mp4 --mode multi --use_cv2
```
**Single Object Tracking:**

```bash
python main.py --input videos/rolling_ball.mp4 --output results/ball.mp4 --mode single --use_cv2
```

**Using the Pure NumPy Backend (Educational):**

*Note: This is significantly slower as it performs convolutions manually in Python.*

```bash
python main.py --input videos/input.mp4 --output results/numpy_test.mp4
```
*(Omit the --use_cv2 flag to default to NumPy backend)*

# Arguments:

--input: Path to source video.

--output: Path to save the annotated result.

--mode: single or multi.

--use_cv2: If set, uses OpenCV algorithms. If omitted, uses manual NumPy math.

--pixel_to_meter: Conversion factor for physics calculations (default 0.01).

--min_area / --max_area: Thresholds to ignore noise or background shifts.

## 2. Simplified Demo

For a quick demonstration without the complex physics data:


``` bash
python simple_demo.py
```

Edit the INPUT_VIDEO variable inside simple_demo.py before running.

## 🧠 How It Works

**Preprocessing:** Convert frames to grayscale and apply Gaussian Blur to reduce noise.

**Frame Differencing:** Calculate the absolute difference between the current frame and the previous frame (|Current - Previous|).

**Thresholding:** Pixels with a change intensity above a certain threshold are marked as "Motion".

**Morphological Ops:** Dilation and Erosion are applied to close gaps in the motion mask.

**Contour Detection:** Identify shapes in the binary mask.

**Kinematics (Physics):**

Velocity 
𝑣 = Δ 𝑑 / Δ 𝑡

Acceleration 
a = Δ v / Δ t

Jerk j = Δ a / Δ t

Jounce s = Δ j / Δ t

## 📝 License

This project is open-source. Feel free to use it for educational purposes or demonstrations.
