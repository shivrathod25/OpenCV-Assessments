"""
Assessment M10-A1: Module 10 - Computer Vision (CV) Fundamentals + Projects
Section D — AI-Augmented Learning
File 2 of 2: ai_corrected.py (Debugged & Improved Version)

Sample Images Tested:
  - High texture: sample_biryani.jpg (in ../sample_images/sample_biryani.jpg)
  - Low texture : sample_soup.jpg (in ../sample_images/sample_soup.jpg)
Output File Saved: ai_edge_output.jpg
"""

import os
import sys
import cv2
import numpy as np


def compute_adaptive_canny(blurred_gray, sigma=0.33):
    """Compute adaptive Canny thresholds from median pixel intensity."""
    median_val = float(np.median(blurred_gray))
    low_thresh = int(max(15, (1.0 - sigma) * median_val))
    high_thresh = int(min(255, max(low_thresh + 40, (1.0 + sigma) * median_val)))
    return cv2.Canny(blurred_gray, low_thresh, high_thresh), low_thresh, high_thresh


def main():
    print("=" * 60)
    print("Section D - AI-Augmented Learning (Corrected Pipeline)")
    print("=" * 60)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))

    # Allow passing a test image name/path via CLI, defaulting to sample_biryani.jpg
    image_name = sys.argv[1] if len(sys.argv) > 1 else "sample_biryani.jpg"
    if os.path.isfile(image_name):
        image_path = os.path.abspath(image_name)
    else:
        image_path = os.path.join(project_root, "sample_images", image_name)

    output_filename = "ai_edge_output.jpg"
    output_path = os.path.join(script_dir, output_filename)

    # Fix 1: Validate that the input image was loaded successfully
    print(f"Loading image: {os.path.basename(image_path)}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image '{image_path}'. Check the file path.")
        sys.exit(1)

    # Processing pipeline: resize to 300x300 (INTER_AREA), grayscale, Gaussian blur (5x5)
    resized_color = cv2.resize(image, (300, 300), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized_color, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), sigmaX=0)

    # Fix 2: Use adaptive median-based Canny thresholds instead of brittle hardcoded values
    edges, low_t, high_t = compute_adaptive_canny(blurred)
    print(f"Adaptive Canny thresholds applied: low={low_t}, high={high_t}")

    # Count and print total edge pixels using cv2.countNonZero()
    edge_count = cv2.countNonZero(edges)
    print(f"Total edge pixels detected: {edge_count}")

    # Fix 3: Match dimensions (300x300) AND convert 1-channel edges to 3-channel BGR before cv2.hconcat()
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    combined = cv2.hconcat([resized_color, edges_bgr])

    # Save edge map to disk as ai_edge_output.jpg and confirm
    if cv2.imwrite(output_path, edges):
        print(f"Confirmation: Saved '{output_filename}' successfully (Total edge pixels: {edge_count}).")
    else:
        print(f"Error: Failed to save '{output_filename}'.")
        sys.exit(1)

    # Display side-by-side comparison in a single named window
    cv2.imshow("Section D - Original (300x300) vs Canny Edge Map", combined)
    print("Press any key in the image window to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
