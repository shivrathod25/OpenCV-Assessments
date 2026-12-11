# Section D — AI-Augmented Learning Submission

## 1. Exact Prompt Given to the AI Tool

> *"Write a Python program using OpenCV (`cv2`) that loads a food-item image from disk, resizes it to `300×300`, converts it to grayscale, applies a `5×5` Gaussian blur, and runs Canny edge detection. Count and print the total number of edge pixels using `cv2.countNonZero()`. Display the original colour image and the final edge map side-by-side in one named window using `cv2.hconcat()`, save the edge map as `ai_edge_output.jpg`, and print a confirmation message containing the edge pixel count and saved filename."*

---

## 2. Files Submitted

- Original AI-generated code: [ai_original.py](file:///E:/TOPS%20Classes/Assignment/OpenCV%20Assessments/Section_D_AI_Augmented_Learning/ai_original.py)
- Manually debugged & corrected code: [ai_corrected.py](file:///E:/TOPS%20Classes/Assignment/OpenCV%20Assessments/Section_D_AI_Augmented_Learning/ai_corrected.py)
- Output edge map: [ai_edge_output.jpg](file:///E:/TOPS%20Classes/Assignment/OpenCV%20Assessments/Section_D_AI_Augmented_Learning/ai_edge_output.jpg)

---

## 3. Explanation of Changes (3–4 Line Note)

The original AI code crashed at `cv2.hconcat([image, edges])` because `image` retained its raw resolution (`864×1152`) and 3 BGR channels while `edges` was `300×300` and 1-channel grayscale, and it also lacked a file-not-found check and used rigid hardcoded Canny thresholds `(100, 200)`. In `ai_corrected.py`, I added `image is None` validation, concatenated the `300×300` resized colour image with `cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)` so dimensions and channels match, and replaced hardcoded Canny thresholds with median-based adaptive thresholds so both high-texture dishes (biryani) and smooth low-texture dishes (tomato soup) are handled reliably.

---

## 4. Step 2 Observed Test Results (Without AI)

- **`ai_original.py` (`sample_biryani.jpg`):** Printed `Total edge pixels detected: 9858` and then crashed with `cv2.error: (-215:Assertion failed) src[i].dims <= 2 && src[i].rows == src[0].rows && src[i].type() == src[0].type() in function 'cv::hconcat'`.
- **`ai_corrected.py` (`sample_biryani.jpg`, high texture):** Adaptive thresholds `low=62, high=123` → **`12,460` edge pixels**, side-by-side display succeeded, saved `ai_edge_output.jpg`.
- **`ai_corrected.py` (`sample_soup.jpg`, low texture):** Adaptive thresholds `low=136, high=255` → **`1,201` edge pixels**, side-by-side display succeeded, saved `ai_edge_output.jpg`.
