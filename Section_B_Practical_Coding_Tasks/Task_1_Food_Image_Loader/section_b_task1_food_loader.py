"""
Assessment M10-A1: Module 10 - Computer Vision (CV) Fundamentals + Projects
Section B — Practical Coding Tasks
Task 1: Food Image Loader and Inspector

Sample Image Used: sample_biryani.jpg (located in ../../sample_images/sample_biryani.jpg)
Output File Saved: grayscale_food.jpg
"""

import os
import sys
import cv2


def main():
    print("=" * 60)
    print("Section B - Task 1: Food Image Loader and Inspector")
    print("=" * 60)

    # Resolve paths relative to this script so it runs cleanly from any working directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    image_filename = "sample_biryani.jpg"
    image_path = os.path.join(project_root, "sample_images", image_filename)
    output_filename = "grayscale_food.jpg"
    output_path = os.path.join(script_dir, output_filename)

    # 1. Load the food image using cv2.imread() and verify it was read successfully
    print(f"Loading sample image: {image_filename}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load '{image_filename}' from '{image_path}'.")
        print("Please ensure the sample image file exists and is a valid image.")
        sys.exit(1)

    # 2. Extract and print height, width, and number of colour channels from .shape
    if len(image.shape) == 3:
        height, width, channels = image.shape
    else:
        height, width = image.shape
        channels = 1

    print(f"Image Properties for '{image_filename}':")
    print(f"  Height   : {height} pixels")
    print(f"  Width    : {width} pixels")
    print(f"  Channels : {channels}")

    # 3. Convert the image to grayscale using cv2.cvtColor()
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Display both original colour image and grayscale version in separate named windows
    # Resize display copies only if very large so they fit comfortably on screen
    cv2.namedWindow("Section B Task 1 - Original Colour Food Image", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Section B Task 1 - Grayscale Food Image", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Section B Task 1 - Original Colour Food Image", 640, 480)
    cv2.resizeWindow("Section B Task 1 - Grayscale Food Image", 640, 480)

    cv2.imshow("Section B Task 1 - Original Colour Food Image", image)
    cv2.imshow("Section B Task 1 - Grayscale Food Image", gray_image)

    # 4. Save the grayscale image to disk as grayscale_food.jpg using cv2.imwrite()
    saved = cv2.imwrite(output_path, gray_image)
    if saved:
        print(f"Grayscale image successfully saved as: {output_filename}")
    else:
        print(f"Error: Failed to save grayscale image to {output_path}.")
        cv2.destroyAllWindows()
        sys.exit(1)

    print("Press any key in an image window to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
