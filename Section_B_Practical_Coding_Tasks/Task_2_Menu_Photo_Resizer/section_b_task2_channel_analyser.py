"""
Assessment M10-A1: Module 10 - Computer Vision (CV) Fundamentals + Projects
Section B — Practical Coding Tasks
Task 2: Menu Photo Resizer and Colour Channel Analyser

Sample Image Used: sample_biryani.jpg (located in ../../sample_images/sample_biryani.jpg)
"""

import os
import sys
import cv2
import numpy as np


def main():
    print("=" * 60)
    print("Section B - Task 2: Menu Photo Resizer and Colour Channel Analyser")
    print("=" * 60)

    # Resolve sample image path relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    image_filename = "sample_biryani.jpg"
    image_path = os.path.join(project_root, "sample_images", image_filename)

    # Load the food image and validate
    print(f"Loading sample image: {image_filename}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load '{image_filename}' from '{image_path}'.")
        sys.exit(1)

    # 1. Resize to exactly 256x256 pixels using cv2.INTER_AREA (best for downscaling)
    resized_image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    print(f"Resized image dimensions: {resized_image.shape[1]}x{resized_image.shape[0]} pixels")

    # 2. Split into B, G, and R channels using cv2.split() and compute average intensity
    blue_channel, green_channel, red_channel = cv2.split(resized_image)

    avg_blue = float(np.mean(blue_channel))
    avg_green = float(np.mean(green_channel))
    avg_red = float(np.mean(red_channel))

    print("Average Pixel Intensity per Channel (0-255):")
    print(f"  Blue  (B): {avg_blue:.2f}")
    print(f"  Green (G): {avg_green:.2f}")
    print(f"  Red   (R): {avg_red:.2f}")

    # 4. One-line summary identifying the dominant colour channel
    channel_averages = {"Blue": avg_blue, "Green": avg_green, "Red": avg_red}
    dominant_channel = max(channel_averages, key=channel_averages.get)

    colour_meaning = {
        "Red": "warm red, orange, or golden-brown tones (typical of spiced/saffron/tomato dishes)",
        "Green": "fresh green tones (typical of herbs, leafy greens, or salads)",
        "Blue": "cool blue/neutral tones (typical of cool lighting or light ceramic plates)",
    }
    print(
        f"Summary: The {dominant_channel} channel has the highest average intensity "
        f"({channel_averages[dominant_channel]:.2f}), suggesting {colour_meaning[dominant_channel]} dominate the dish."
    )

    # 3. Display the resized image and all 3 individual channels (grayscale) in separate windows
    cv2.imshow("Section B Task 2 - Resized Menu Photo (256x256)", resized_image)
    cv2.imshow("Section B Task 2 - Blue Channel (Grayscale)", blue_channel)
    cv2.imshow("Section B Task 2 - Green Channel (Grayscale)", green_channel)
    cv2.imshow("Section B Task 2 - Red Channel (Grayscale)", red_channel)

    print("Press any key in an image window to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
