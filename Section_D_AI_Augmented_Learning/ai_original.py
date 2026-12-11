"""
Assessment M10-A1: Module 10 - Computer Vision (CV) Fundamentals + Projects
Section D — AI-Augmented Learning
File 1 of 2: ai_original.py (Initial AI-Generated Version — Before Manual Debugging)

Sample Image Used: sample_biryani.jpg (in ../sample_images/sample_biryani.jpg)
Note: This initial version contains real bugs/limitations caught during Step 2 testing:
  1. Missing file-not-found check after cv2.imread().
  2. cv2.hconcat([image, edges]) crashes due to both resolution mismatch
     (original 864x1152 vs 300x300) and channel mismatch (3-channel BGR vs 1-channel edge map).
  3. Hardcoded Canny thresholds (100, 200) are inflexible across varying food contrast.
"""

import os
import cv2

script_dir = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.abspath(os.path.join(script_dir, "..", "sample_images", "sample_biryani.jpg"))

# Read the food-item image from disk
image = cv2.imread(image_path)

# Processing pipeline: resize to 300x300, grayscale, Gaussian blur (5x5), Canny
resized = cv2.resize(image, (300, 300))
gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blurred, 100, 200)

# Count and print total edge pixels
edge_count = cv2.countNonZero(edges)
print(f"Total edge pixels detected: {edge_count}")

# Display original colour image and final edge map side-by-side (fails on size/channel mismatch!)
combined = cv2.hconcat([image, edges])
cv2.imshow("Original vs Canny Edges", combined)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Save edge map to disk
output_path = os.path.join(script_dir, "ai_edge_output.jpg")
cv2.imwrite(output_path, edges)
print(f"Saved ai_edge_output.jpg with {edge_count} edge pixels.")
