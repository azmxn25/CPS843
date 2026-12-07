# CPS843 Computer Vision Assignments

This repository contains five Python assignments completed for CPS843 (Computer Vision). The projects cover image processing, edge detection, model fitting, feature matching, camera calibration, and stereo reconstruction.

## Assignment Overview

| Assignment | Topic | Main implementation |
|---|---|---|
| [Assignment 1](./Assignment_1/) | Image noise reduction and histogram equalization | `assignment1.py` |
| [Assignment 2](./Assignment_2/) | Sharpening and Canny edge detection | `assignment2.py` |
| [Assignment 3](./Assignment_3/) | Least-squares fitting and robust RANSAC estimation | `assignment3.py` |
| [Assignment 4](./Assignment_4/) | SIFT feature detection, matching, and homography estimation | `assignment4.py` |
| [Assignment 5](./Assignment_5/) | Camera calibration and stereo 3D reconstruction | `calibrate.py`, `stereo.py`, `evaluate_depth.py` |

## Assignment 1: Noise Reduction and Histogram Equalization

**Part 1 - Noise reduction by image averaging**

- Loads a clean grayscale image.
- Adds Gaussian noise with variance `0.01`.
- Creates averages from `K = 5`, `10`, `50`, and `100` noisy samples.
- Calculates and plots MSE as a function of `K`.

**Part 2 - Histogram equalization**

- Computes the image histogram and cumulative distribution function.
- Builds a 256-entry intensity mapping lookup table.
- Displays the original and equalized images and histograms.

**Run**

```powershell
cd Assignment_1
python assignment1.py
```

**Selected outputs**

- [Averaging results](./Assignment_1/images/part1_averaging_results.png)
- [MSE plot](./Assignment_1/images/part1_mse_plot.png)
- [Histogram equalization](./Assignment_1/images/part2_histogram_equalization.png)
- [Mapping function](./Assignment_1/images/part2_mapping_function.png)

## Assignment 2: Sharpening and Canny Edge Detection

**Part 1 - Unsharp masking and high-boost filtering**

- Applies Gaussian blur.
- Computes an unsharp mask.
- Compares standard unsharp masking with high-boost gains `k = 1`, `2`, and `4.5`.

**Part 2 - Canny edge detection**

- Compares small and large Gaussian smoothing scales.
- Tests several low/high hysteresis threshold pairs.
- Demonstrates the roles of non-maximum suppression and hysteresis.

**Run**

```powershell
cd Assignment_2
python assignment2.py
```

**Selected outputs**

- [Sharpening comparison](./Assignment_2/output/part1_sharpening_comparison.png)
- [Canny comparison](./Assignment_2/output/part2_canny_comparison.png)
- [NMS and hysteresis](./Assignment_2/output/part2_nms_hysteresis.png)

## Assignment 3: Model Fitting and Robust Estimation

**Part 1 - Least-squares fitting**

- Fits linear and quadratic models using normal equations.
- Reports coefficients, training MSE, and predictions at `x = 12`.
- Exports a comparison table and fitted-model figure.

**Part 2 - RANSAC and OLS**

- Fits a line to data containing outliers.
- Compares complete-data OLS with RANSAC plus inlier OLS refitting.
- Performs threshold and iteration sweeps.
- Tests seed stability and reports RANSAC point classifications.

**Run**

```powershell
cd Assignment_3
python assignment3.py
```

**Outputs**

- [Linear and quadratic fits](./Assignment_3/figure1_least_squares.png)
- [RANSAC versus OLS](./Assignment_3/figure2_ransac_vs_ols.png)
- [RANSAC parameter sweep](./Assignment_3/figure3_ransac_sweep.png)
- [Part 1 comparison](./Assignment_3/part1_comparison.csv)
- [Baseline comparison](./Assignment_3/part2_baseline_comparison.csv)
- [Parameter sweep](./Assignment_3/part2_parameter_sweep.csv)
- [Point classifications](./Assignment_3/part2_point_classification.csv)
- [Seed stability](./Assignment_3/part2_seed_stability.csv)

## Assignment 4: Feature Detection and Matching

**Part 1 - SIFT features and matching**

- Detects SIFT keypoints and 128-dimensional descriptors in two image sets.
- Uses brute-force L2 matching with Lowe's ratio test (`0.75`).
- Estimates a homography with RANSAC.
- Exports keypoint and match visualizations plus a numerical summary.

**Part 2 - Image frames and panorama data**

The repository also includes a sequence of 14 frames and a panorama image in `part2/`.

**Run**

```powershell
cd Assignment_4
python -m pip install -r requirements.txt
python assignment4.py
```

**Selected outputs**

- [Set A keypoints](./Assignment_4/outputs/set_a_keypoints_1.png)
- [Set A matches](./Assignment_4/outputs/set_a_matches.png)
- [Set B keypoints](./Assignment_4/outputs/set_b_keypoints_1.png)
- [Set B matches](./Assignment_4/outputs/set_b_matches.png)
- [SIFT results](./Assignment_4/outputs/sift_results.csv)
- [Panorama](./Assignment_4/part2/panorama/pano.jpg)

## Assignment 5: Camera Calibration and Stereo Reconstruction

**Part 1 - Camera calibration**

- Detects chessboard corners across 10 to 15 calibration views.
- Refines corners and calibrates the intrinsic camera matrix and distortion coefficients.
- Computes per-view and overall reprojection error.
- Generates undistorted images and a visualization of camera poses.

**Part 2 - Stereo vision and depth**

- Validates a rectified Middlebury stereo pair.
- Uses SIFT and RANSAC to verify epipolar geometry.
- Computes a disparity map with Semi-Global Block Matching.
- Converts disparity to metric depth and exports:
  - A normalized disparity visualization
  - A colored 3D point cloud as PLY
  - Point-cloud angle views
  - Stereo results and benchmark accuracy metrics

**Run**

```powershell
cd Assignment_5
python -m pip install -r requirements.txt

python calibrate.py
python stereo.py
python evaluate_depth.py
```

**Selected outputs**

- [Calibration results](./Assignment_5/outputs/calibration/results.json)
- [Camera poses](./Assignment_5/outputs/calibration/camera_poses.png)
- [Disparity map](./Assignment_5/outputs/stereo/disparity_normalized.png)
- [Disparity error](./Assignment_5/outputs/stereo/disparity_absolute_error.png)
- [Accuracy metrics](./Assignment_5/outputs/stereo/accuracy_metrics.json)

## Repository Structure

```text
CPS843/
|-- Assignment_1/  # Averaging and histogram equalization
|-- Assignment_2/  # Unsharp masking and Canny edges
|-- Assignment_3/  # OLS and RANSAC
|-- Assignment_4/  # SIFT matching and homographies
|-- Assignment_5/  # Camera calibration and stereo depth
`-- README.md
```

## Common Dependencies

The assignments use NumPy, OpenCV, Matplotlib, and Pillow. Assignment 4 and Assignment 5 include their own `requirements.txt` files:

```powershell
python -m pip install -r Assignment_4/requirements.txt
python -m pip install -r Assignment_5/requirements.txt
```
