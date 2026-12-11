"""
Assessment M10-A1: Module 10 - Computer Vision (CV) Fundamentals + Projects
Section B — Practical Coding Tasks
Task 3: Packaging Label Transformer and Edge Scanner

Sample Image Used: sample_packaging_label.jpg (located in ../../sample_images/sample_packaging_label.jpg)
Output File Saved: label_edges.jpg
"""

import os
import sys
import cv2
import numpy as np


def rotate_image_no_crop(image, angle_degrees):
    """
    Rotate an image around its center using cv2.getRotationMatrix2D() and cv2.warpAffine(),
    expanding the output canvas so corners are not clipped (critical for non-square images).
    Note: OpenCV uses positive angles for counter-clockwise rotation, so -90 rotates 90 deg clockwise.
    """
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)

    rotation_matrix = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)
    cos_val = abs(rotation_matrix[0, 0])
    sin_val = abs(rotation_matrix[0, 1])

    # Compute new bounding dimensions so the full rotated image fits cleanly
    new_width = int((height * sin_val) + (width * cos_val))
    new_height = int((height * cos_val) + (width * sin_val))

    # Adjust translation to center the rotated image in the new canvas
    rotation_matrix[0, 2] += (new_width / 2.0) - center[0]
    rotation_matrix[1, 2] += (new_height / 2.0) - center[1]

    return cv2.warpAffine(image, rotation_matrix, (new_width, new_height))


def main():
    print("=" * 60)
    print("Section B - Task 3: Packaging Label Transformer and Edge Scanner")
    print("=" * 60)

    # Resolve paths relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    image_filename = "sample_packaging_label.jpg"
    image_path = os.path.join(project_root, "sample_images", image_filename)
    output_filename = "label_edges.jpg"
    output_path = os.path.join(script_dir, output_filename)

    # Load packaging image
    print(f"Loading sample packaging image: {image_filename}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load '{image_filename}' from '{image_path}'.")
        sys.exit(1)

    print(f"Original image shape: {image.shape}")

    # 1a. Rotate 90 degrees clockwise (-90 in OpenCV convention)
    rotated = rotate_image_no_crop(image, -90)
    rot_h, rot_w = rotated.shape[:2]
    print(f"Rotated 90 deg clockwise shape: {rotated.shape}")

    # 1b. Crop the lower-right quadrant of the rotated result using NumPy slicing
    cropped = rotated[rot_h // 2 :, rot_w // 2 :]
    print(f"Cropped lower-right quadrant shape: {cropped.shape}")

    # 2. Flip the cropped region horizontally using cv2.flip() (flipCode=1)
    flipped = cv2.flip(cropped, 1)
    print(f"Flipped horizontally shape: {flipped.shape}")

    # Display result after each step in three separate clearly labelled windows
    cv2.namedWindow("Section B Task 3 - Step 1: Rotated 90 deg Clockwise", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Section B Task 3 - Step 2: Cropped Lower-Right Quadrant", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Section B Task 3 - Step 3: Flipped Horizontally", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Section B Task 3 - Step 1: Rotated 90 deg Clockwise", 450, 600)
    cv2.resizeWindow("Section B Task 3 - Step 2: Cropped Lower-Right Quadrant", 400, 500)
    cv2.resizeWindow("Section B Task 3 - Step 3: Flipped Horizontally", 400, 500)

    cv2.imshow("Section B Task 3 - Step 1: Rotated 90 deg Clockwise", rotated)
    cv2.imshow("Section B Task 3 - Step 2: Cropped Lower-Right Quadrant", cropped)
    cv2.imshow("Section B Task 3 - Step 3: Flipped Horizontally", flipped)

    # 3. Apply Gaussian blur (kernel size 5x5, sigmaX=0) to suppress noise before edge analysis
    gray_flipped = cv2.cvtColor(flipped, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray_flipped, (5, 5), sigmaX=0)

    # 4. Run Canny edge detection, display in 'Label Edges', and save as label_edges.jpg
    low_threshold = 60
    high_threshold = 160
    edges = cv2.Canny(blurred, low_threshold, high_threshold)
    print(f"Canny edge detection complete (thresholds: {low_threshold}, {high_threshold}).")
    print(f"Detected edge pixels: {cv2.countNonZero(edges)}")

    cv2.namedWindow("Label Edges", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Label Edges", 400, 500)
    cv2.imshow("Label Edges", edges)

    if cv2.imwrite(output_path, edges):
        print(f"Edge map saved successfully as: {output_filename}")
    else:
        print(f"Error: Failed to save edge map to {output_path}.")
        cv2.destroyAllWindows()
        sys.exit(1)

    print("Press any key in an image window to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
