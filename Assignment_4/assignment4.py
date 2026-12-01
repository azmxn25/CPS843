
# ============================================================
# Assignment 4 - Feature Detection, Matching & Image Stitching
# Name: Azman Nazim
# Date: 2026-11-14
# ============================================================
from pathlib import Path
import csv
import cv2
import numpy as np
import matplotlib
# Use a non-interactive backend to save figures without opening windows.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# Define project directories and the Lowe's ratio test threshold.
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
RATIO = 0.75
SETS = {
    'A': ROOT / 'part1' / 'set_a',
    'B': ROOT / 'part1' / 'set_b'
}
def image_pair(folder):
    # Find the two input images in the specified dataset folder.
    files = sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in {
            '.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'
        }
    )
    # Ensure exactly two images are available for matching.
    if len(files) != 2:
        raise ValueError(
            f'{folder}: expected exactly 2 images, found {len(files)}. '
            'Add two overlapping scene photos.'
        )
    # Load both images in BGR colour format.
    images = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in files]
    if any(im is None for im in images):
        raise ValueError(f'Could not read both images from {folder}')
    return files, images
def save_rgb(path, bgr, title):
    # Convert OpenCV's BGR format to RGB for Matplotlib display.
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    # Add a title and save the visualization.
    ax.set_title(title)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches='tight')
    plt.close(fig)
def run_set(letter, folder):
    # Load the two images belonging to the current dataset.
    paths, color = image_pair(folder)
    # Resize images to a maximum dimension of 1600 pixels.
    # Preserve the aspect ratio to avoid geometric distortion.
    MAX_SIZE = 1600
    resized_images = []
    for img in color:
        height, width = img.shape[:2]
        scale = min(1.0, MAX_SIZE / max(width, height))
        if scale < 1.0:
            img = cv2.resize(
                img,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA
            )
        resized_images.append(img)
    color = resized_images
    # Convert images to grayscale for SIFT feature detection.
    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in color]
    # Initialize SIFT and extract keypoints and descriptors.
    # Each SIFT descriptor contains 128 values.
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(grays[0], None)
    kp2, des2 = sift.detectAndCompute(grays[1], None)
    # Verify that sufficient valid descriptors were detected.
    if des1 is None or des2 is None or len(des2) < 2:
        raise ValueError(
            f'Set {letter}: not enough textured features to match. '
            'Take clearer, overlapping photographs.'
        )
    if des1.shape[1] != 128 or des2.shape[1] != 128:
        raise AssertionError('SIFT must yield 128-dimensional descriptors')
    # Match descriptors using brute-force Euclidean (L2) distance.
    # Find the two nearest neighbours for each descriptor.
    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    raw = matcher.knnMatch(des1, des2, k=2)
    # Apply Lowe's ratio test (threshold = 0.75).
    # Keep a match only when its nearest neighbour is sufficiently
    # closer than the second-nearest neighbour.
    good = [
        m
        for pair in raw if len(pair) == 2
        for m, n in [pair]
        if m.distance < RATIO * n.distance
    ]
    # Sort accepted matches by descriptor distance.
    good.sort(key=lambda m: m.distance)
    # Draw detected SIFT keypoints on both input images.
    # Circle size indicates the scale of each detected feature.
    for i, (img, kp) in enumerate(zip(color, [kp1, kp2]), start=1):
        viz = cv2.drawKeypoints(
            img,
            kp,
            None,
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )
        save_rgb(
            OUT / f'set_{letter.lower()}_keypoints_{i}.png',
            viz,
            f'Set {letter}: image {i} - {len(kp)} SIFT keypoints'
        )
    # Display up to 100 accepted matches to avoid clutter.
    # Lines connect corresponding keypoints between the images.
    matched_img = cv2.drawMatches(
        color[0], kp1,
        color[1], kp2,
        good[:100],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    save_rgb(
        OUT / f'set_{letter.lower()}_matches.png',
        matched_img,
        f'Set {letter}: {len(good)} accepted matches '
        f'(up to 100 displayed); ratio < {RATIO}'
    )
    # Use RANSAC to estimate a homography from accepted matches.
    # RANSAC rejects geometrically inconsistent correspondences.
    # The 4.0 threshold is the reprojection error tolerance in pixels.
    inliers = ''
    if len(good) >= 4:
        src = np.float32(
            [kp1[m.queryIdx].pt for m in good]
        ).reshape(-1, 1, 2)
        dst = np.float32(
            [kp2[m.trainIdx].pt for m in good]
        ).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        # Count matches consistent with the estimated homography.
        if H is not None and mask is not None:
            inliers = int(mask.sum())
    # Return numerical results for the comparison table.
    return {
        'set': letter,
        'image_1': paths[0].name,
        'image_2': paths[1].name,
        'keypoints_1': len(kp1),
        'keypoints_2': len(kp2),
        'descriptor_dimensions': des1.shape[1],
        'knn_pairs': sum(len(pair) == 2 for pair in raw),
        'good_matches': len(good),
        'homography_inliers': inliers
    }
def main():
    # Run SIFT feature detection and matching for both image sets.
    rows = []
    for letter, folder in SETS.items():
        rows.append(run_set(letter, folder))
    # Export all experimental measurements to a CSV file.
    with (OUT / 'sift_results.csv').open(
        'w', newline='', encoding='utf-8'
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Print the results to the VS Code terminal.
    for row in rows:
        print(row)
    print('Saved all figures and numeric results in outputs/.')
# Execute the program when this file is run directly.
if __name__ == '__main__':
    main()
