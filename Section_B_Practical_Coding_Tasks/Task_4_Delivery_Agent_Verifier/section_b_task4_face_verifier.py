"""
Assessment M10-A1: Module 10 - Computer Vision (CV) Fundamentals + Projects
Section B — Practical Coding Tasks
Task 4: Live Delivery Agent Face Verifier

Input Source: Default live webcam feed via cv2.VideoCapture(0)
Haar Cascade: haarcascade_frontalface_default.xml
Output File Saved on 's' keypress: agent_snapshot.jpg
"""

import os
import sys
import cv2


def main():
    print("=" * 60)
    print("Section B - Task 4: Live Delivery Agent Face Verifier")
    print("=" * 60)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    snapshot_filename = "agent_snapshot.jpg"
    snapshot_path = os.path.join(script_dir, snapshot_filename)

    # Load Haar cascade classifier for frontal face detection
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print(f"Error: Could not load Haar cascade from '{cascade_path}'.")
        sys.exit(1)

    # Open default webcam using cv2.VideoCapture(0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access default webcam (cv2.VideoCapture(0)).")
        print("Please ensure a webcam is connected and not in use by another application.")
        sys.exit(1)

    print("Webcam opened successfully.")
    print("Controls: Press 's' to save snapshot (agent_snapshot.jpg), 'q' to quit.")

    window_title = "Delivery Agent Verifier"

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Warning: Failed to read frame from webcam. Exiting...")
                break

            # Convert frame to grayscale for Haar cascade face detection
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Detect frontal faces with minNeighbors=6 and minSize=(80, 80) to minimise false positives
            faces = face_cascade.detectMultiScale(
                gray_frame,
                scaleFactor=1.1,
                minNeighbors=6,
                minSize=(80, 80),
            )

            # Draw green bounding box and 'Agent Detected' label above each face
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                text_y = max(y - 10, 25)
                cv2.putText(
                    frame,
                    "Agent Detected",
                    (x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow(window_title, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                if cv2.imwrite(snapshot_path, frame):
                    print(f"Snapshot saved successfully as: {snapshot_filename}")
                else:
                    print(f"Error: Could not save snapshot to '{snapshot_path}'.")
            elif key == ord("q"):
                print("Quit requested. Closing webcam feed...")
                break
    finally:
        # Release capture object and close all windows cleanly
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam released and all windows closed cleanly.")


if __name__ == "__main__":
    main()
