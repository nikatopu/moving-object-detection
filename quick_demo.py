import cv2

# Settings
INPUT_VIDEO = "in/mandarins-v1.mp4"    # Replace with your video path
OUTPUT_VIDEO = "out/demo.mp4"
MIN_AREA = 500                  # Ignore noise smaller than this (in pixels)

def main():
    cap = cv2.VideoCapture(INPUT_VIDEO)

    # Prepare video saver
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    prev_frame = None

    print(f"Processing {INPUT_VIDEO}...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Pre-processing: Grayscale and Blur
        # We blur to reduce camera noise, otherwise every pixel looks like it moved.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (21, 21), 0)

        # Initialize first frame
        if prev_frame is None:
            prev_frame = gray_blur
            continue

        # 2. Motion Detection: Absolute Difference
        # Calculate the absolute difference between the current frame and the previous one.
        diff = cv2.absdiff(prev_frame, gray_blur)

        # 3. Thresholding
        # Turn the difference into a binary mask (Black & White).
        # Pixel difference > 25 becomes White (Motion), others Black.
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

        # 4. Dilate to fill in holes
        # Expands the white regions to make objects solid.
        thresh = cv2.dilate(thresh, None, iterations=2)

        # 5. Find Contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 6. Draw Bounding Boxes
        for contour in contours:
            if cv2.contourArea(contour) < MIN_AREA:
                continue

            (x, y, w, h) = cv2.boundingRect(contour)

            # Draw rectangle (Green)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Label
            cv2.putText(frame, "Moving", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Update previous frame for the next loop
        prev_frame = gray_blur

        # Show live feed
        cv2.imshow("Motion Feed", frame)

        # Save frame
        out.write(frame)

        # Press 'q' to quit early
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Done! Saved to {OUTPUT_VIDEO}")

if __name__ == "__main__":
    main()