# ============================================================
# Assignment 4 -  Feature Detection, Matching & Image Stitching
# Name: Azman Nazim
# Date: 2026-11-14
# ============================================================
from pathlib import Path
import csv
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
RATIO = 0.75
SETS = {'A': ROOT / 'part1' / 'set_a', 'B': ROOT / 'part1' / 'set_b'}
def image_pair(folder):
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'})
    if len(files) != 2:
        raise ValueError(f'{folder}: expected exactly 2 images, found {len(files)}. Add two overlapping scene photos.')
    images = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in files]
    if any(im is None for im in images):
        raise ValueError(f'Could not read both images from {folder}')
    return files, images
def save_rgb(path, bgr, title):
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    ax.set_title(title)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches='tight')
    plt.close(fig)
def run_set(letter, folder):
    paths, color = image_pair(folder)
    # Resize images to a maximum dimension of 1600 pixels.
    # Keep the original aspect ratio.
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
    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in color]
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(grays[0], None)
    kp2, des2 = sift.detectAndCompute(grays[1], None)
    if des1 is None or des2 is None or len(des2) < 2:
        raise ValueError(f'Set {letter}: not enough textured features to match. Take clearer, overlapping photographs.')
    if des1.shape[1] != 128 or des2.shape[1] != 128:
        raise AssertionError('SIFT must yield 128-dimensional descriptors')
    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    raw = matcher.knnMatch(des1, des2, k=2)
    good = [m for pair in raw if len(pair) == 2 for m, n in [pair] if m.distance < RATIO * n.distance]
    good.sort(key=lambda m: m.distance)
    for i, (img, kp) in enumerate(zip(color, [kp1, kp2]), start=1):
        viz = cv2.drawKeypoints(img, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        save_rgb(OUT / f'set_{letter.lower()}_keypoints_{i}.png', viz,
                 f'Set {letter}: image {i} - {len(kp)} SIFT keypoints')
    matched_img = cv2.drawMatches(color[0], kp1, color[1], kp2, good[:100], None,
                                 flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    save_rgb(OUT / f'set_{letter.lower()}_matches.png', matched_img,
             f'Set {letter}: {len(good)} accepted matches (up to 100 displayed); ratio < {RATIO}')
    inliers = ''
    if len(good) >= 4:
        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if H is not None and mask is not None:
            inliers = int(mask.sum())
    return {'set': letter, 'image_1': paths[0].name, 'image_2': paths[1].name,
            'keypoints_1': len(kp1), 'keypoints_2': len(kp2),
            'descriptor_dimensions': des1.shape[1], 'knn_pairs': sum(len(pair)==2 for pair in raw),
            'good_matches': len(good), 'homography_inliers': inliers}
def main():
    rows = []
    for letter, folder in SETS.items():
        rows.append(run_set(letter, folder))
    with (OUT / 'sift_results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print('Saved all figures and numeric results in outputs/.')
if __name__ == '__main__':
    main()
