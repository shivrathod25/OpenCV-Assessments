"""
Assessment M10-A1: Module 10 - Computer Vision (CV) Fundamentals + Projects
Section C — Mini Capstone Project
Mini Project: Food Delivery Image Quality Inspector

Default Sample Images Available in ../sample_images/:
  - sample_biryani.jpg
  - sample_soup.jpg
  - sample_packaging_label.jpg
"""

import os
import cv2
import numpy as np


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SAMPLE_DIR = os.path.join(PROJECT_ROOT, "sample_images")


def resolve_image_path(user_input):
    """Resolve user-provided path against CWD, script directory, or sample_images folder."""
    cleaned = user_input.strip().strip('"').strip("'")
    if not cleaned:
        return os.path.join(SAMPLE_DIR, "sample_biryani.jpg")

    candidates = [
        cleaned,
        os.path.join(SCRIPT_DIR, cleaned),
        os.path.join(SAMPLE_DIR, cleaned),
        os.path.join(PROJECT_ROOT, cleaned),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)
    return cleaned


def rotate_image_expanded(image, angle_degrees):
    """Rotate image around its center without clipping corners."""
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)

    matrix = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)
    cos_val = abs(matrix[0, 0])
    sin_val = abs(matrix[0, 1])

    new_w = int((height * sin_val) + (width * cos_val))
    new_h = int((height * cos_val) + (width * sin_val))

    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]

    return cv2.warpAffine(image, matrix, (new_w, new_h))


def show_windows_and_wait(window_image_pairs):
    """Display named OpenCV windows and close them after keypress."""
    for title, img in window_image_pairs:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        h, w = img.shape[:2]
        scale = min(640 / max(w, 1), 480 / max(h, 1), 1.0)
        cv2.resizeWindow(title, max(int(w * scale), 256), max(int(h * scale), 256))
        cv2.imshow(title, img)

    print("  [Press any key in an image window to return to the menu...]")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def option_1_load_and_inspect():
    """Option 1: Load image, inspect dimensions, display colour & gray, save <name>_gray.jpg."""
    print("\n--- Option 1: Load & Inspect Image ---")
    print("Available samples: sample_biryani.jpg, sample_soup.jpg, sample_packaging_label.jpg")
    user_entry = input("Enter image filename or full path [Enter for sample_biryani.jpg]: ")
    resolved_path = resolve_image_path(user_entry)

    image = cv2.imread(resolved_path)
    if image is None:
        print(f"Error: Unable to load image at '{resolved_path}'. Please check the path.")
        return None, None

    if len(image.shape) == 3:
        height, width, channels = image.shape
    else:
        height, width = image.shape
        channels = 1

    base_name = os.path.splitext(os.path.basename(resolved_path))[0]
    gray_filename = f"{base_name}_gray.jpg"
    gray_save_path = os.path.join(SCRIPT_DIR, gray_filename)

    print(f"Loaded Image : {os.path.basename(resolved_path)}")
    print(f"Height       : {height} px")
    print(f"Width        : {width} px")
    print(f"Channels     : {channels}")

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if channels == 3 else image.copy()

    if cv2.imwrite(gray_save_path, gray_image):
        print(f"Saved grayscale copy as: {gray_filename}")
    else:
        print(f"Warning: Could not save grayscale copy to {gray_save_path}")

    show_windows_and_wait([
        ("Section C - Option 1: Original Image", image),
        ("Section C - Option 1: Grayscale Image", gray_image),
    ])
    return image, os.path.basename(resolved_path)


def option_2_resize_and_channels(image):
    """Option 2: Resize to 256x256 (INTER_AREA), split B/G/R, print averages, display channels."""
    print("\n--- Option 2: Resize & Analyse Colour Channels ---")
    resized = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    b_chan, g_chan, r_chan = cv2.split(resized)

    avg_b = float(np.mean(b_chan))
    avg_g = float(np.mean(g_chan))
    avg_r = float(np.mean(r_chan))

    print("Resized to 256x256 using cv2.INTER_AREA.")
    print("Average Channel Intensities:")
    print(f"  Blue  (B): {avg_b:.2f}")
    print(f"  Green (G): {avg_g:.2f}")
    print(f"  Red   (R): {avg_r:.2f}")

    show_windows_and_wait([
        ("Section C - Option 2: Blue Channel", b_chan),
        ("Section C - Option 2: Green Channel", g_chan),
        ("Section C - Option 2: Red Channel", r_chan),
    ])


def option_3_transformation_pipeline(image):
    """Option 3: Rotate by user angle, crop central 60%, flip horizontally, display all 3 steps."""
    print("\n--- Option 3: Apply Transformation Pipeline ---")
    while True:
        angle_str = input("Enter rotation angle in degrees (e.g., 90, -45, 30): ").strip()
        try:
            angle = float(angle_str)
            break
        except ValueError:
            print("Invalid number. Please enter a numeric angle in degrees.")

    rotated = rotate_image_expanded(image, angle)
    rot_h, rot_w = rotated.shape[:2]

    # Crop central 60% region (20% margin on each side -> 60% center width & height)
    y_start = int(rot_h * 0.20)
    y_end = int(rot_h * 0.80)
    x_start = int(rot_w * 0.20)
    x_end = int(rot_w * 0.80)
    cropped = rotated[y_start:y_end, x_start:x_end]

    # Flip horizontally
    flipped = cv2.flip(cropped, 1)

    print(f"Rotated by {angle} deg -> shape {rotated.shape}")
    print(f"Central 60% crop   -> shape {cropped.shape}")
    print(f"Horizontal flip    -> shape {flipped.shape}")

    show_windows_and_wait([
        (f"Section C - Option 3: Step 1 Rotated ({angle} deg)", rotated),
        ("Section C - Option 3: Step 2 Central 60% Crop", cropped),
        ("Section C - Option 3: Step 3 Flipped Horizontally", flipped),
    ])


def option_4_edge_quality_scan(image):
    """Option 4: Gaussian blur (5x5) + Canny edges, countNonZero(), and print quality verdict."""
    print("\n--- Option 4: Edge-Based Quality Scan ---")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), sigmaX=0)
    edges = cv2.Canny(blurred, 50, 150)

    edge_pixel_count = cv2.countNonZero(edges)
    verdict = (
        "High texture (good detail)"
        if edge_pixel_count > 5000
        else "Low texture (may need re-shoot)"
    )

    print(f"Total Edge Pixels Detected : {edge_pixel_count}")
    print(f"Quality Verdict            : {verdict}")

    show_windows_and_wait([
        ("Section C - Option 4: Canny Edge Quality Map", edges),
    ])


def main():
    current_image = None
    current_name = None

    while True:
        print("\n" + "=" * 58)
        print("  Section C — Food Delivery Image Quality Inspector")
        print("=" * 58)
        print(f"Active Image: {current_name if current_name else 'None loaded'}")
        print("  1. Load & inspect image")
        print("  2. Resize and analyse colour channels")
        print("  3. Apply transformation pipeline")
        print("  4. Run edge-based quality scan")
        print("  5. Exit")
        print("-" * 58)

        choice = input("Select an option (1-5): ").strip()

        if choice == "1":
            loaded_img, loaded_name = option_1_load_and_inspect()
            if loaded_img is not None:
                current_image = loaded_img
                current_name = loaded_name
        elif choice == "2":
            if current_image is None:
                print("No image loaded yet. Please run Option (1) first.")
            else:
                option_2_resize_and_channels(current_image)
        elif choice == "3":
            if current_image is None:
                print("No image loaded yet. Please run Option (1) first.")
            else:
                option_3_transformation_pipeline(current_image)
        elif choice == "4":
            if current_image is None:
                print("No image loaded yet. Please run Option (1) first.")
            else:
                option_4_edge_quality_scan(current_image)
        elif choice == "5":
            print("Exiting Food Delivery Image Quality Inspector. Goodbye!")
            cv2.destroyAllWindows()
            break
        else:
            print("Invalid choice. Please enter a number from 1 to 5.")


if __name__ == "__main__":
    main()
