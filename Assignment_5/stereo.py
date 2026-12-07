# ============================================================
# Assignment 5 - Camera calibration and 3D reconstruction
# Part 2: Stereo Vision & 3D Reconstruction
# Name: Azman Nazim
# Date: 2026-12-01
# ============================================================
import argparse
import json
import math
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parent
def read_middlebury_calib(path):
    """Read original Middlebury 2014 calib.txt (not OpenCV .npz)."""
    if not path.is_file():
        raise ValueError(f'Missing Middlebury calibration file: {path}')
    items = {}
    for raw in path.read_text(encoding='utf-8-sig').splitlines():
        raw = raw.split('#', 1)[0].strip()
        if '=' in raw:
            k, v = raw.split('=', 1)
            items[k.strip()] = v.strip()
    def matrix(name):
        if name not in items:
            raise ValueError(f'calib.txt is missing {name}')
        value = items[name].strip().strip('[]')
        rows = [[float(x) for x in row.split()] for row in value.split(';')]
        result = np.asarray(rows, dtype=np.float64)
        if result.shape != (3, 3):
            raise ValueError(f'{name} must contain a 3x3 matrix')
        return result
    for name in ('baseline', 'doffs', 'width', 'height'):
        if name not in items:
            raise ValueError(f'calib.txt is missing {name}')
    K0, K1 = matrix('cam0'), matrix('cam1')
    baseline = float(items['baseline'])  # millimetres
    doffs = float(items['doffs'])  # x principal-point offset (pixels)
    width, height = int(items['width']), int(items['height'])
    ndisp = int(items.get('ndisp', '256'))
    if not np.isfinite(K0).all() or not np.isfinite(K1).all() or baseline <= 0 or ndisp <= 0:
        raise ValueError('Invalid Middlebury camera parameters')
    if not np.isclose(doffs, K1[0, 2] - K0[0, 2], atol=1.5):
        print('Warning: doffs differs from cx_right - cx_left; using provided doffs.')
    return K0, K1, baseline, doffs, width, height, ndisp
def save_ply(path, xyz, rgb):
    """Save a colored point cloud to ASCII PLY."""
    with path.open('w', encoding='ascii') as f:
        f.write('ply\nformat ascii 1.0\n')
        f.write(f'element vertex {len(xyz)}\n')
        f.write('property float x\nproperty float y\nproperty float z\n')
        f.write('property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for p, c in zip(xyz, rgb):
            f.write(f'{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {int(c[0])} {int(c[1])} {int(c[2])}\n')
def main():
    p = argparse.ArgumentParser(description='Middlebury rectified stereo matching and metric 3D reconstruction')
    p.add_argument('--left', type=Path, default=ROOT / 'stereo_images' / 'left.png')
    p.add_argument('--right', type=Path, default=ROOT / 'stereo_images' / 'right.png')
    p.add_argument('--calib', type=Path, default=ROOT / 'stereo_images' / 'calib.txt')
    p.add_argument('--out', type=Path, default=ROOT / 'outputs' / 'stereo')
    p.add_argument('--max-width', type=int, default=1200,
                   help='Downsample large pairs, adjusting intrinsics (0 means native resolution)')
    p.add_argument('--num-disparities', type=int, default=None,
                   help='Override Middlebury ndisp; must be a positive multiple of 16 at processed scale')
    p.add_argument('--min-disparity', type=int, default=0)
    args = p.parse_args()

    try:
        K0, K1, baseline, doffs, original_w, original_h, ndisp = read_middlebury_calib(args.calib)
    except (ValueError, OSError) as e:
        p.error(str(e))
    left = cv2.imread(str(args.left), cv2.IMREAD_COLOR)
    right = cv2.imread(str(args.right), cv2.IMREAD_COLOR)
    if left is None or right is None:
        p.error('Cannot read stereo_images/left.png or right.png; check paths.')
    if left.shape != right.shape:
        p.error('Left and right images must have the same dimensions.')
    h0, w0 = left.shape[:2]
    if (w0, h0) != (original_w, original_h):
        p.error(f'calib.txt expects {original_w}x{original_h}, but images are {w0}x{h0}. '
                'Use the matching calib.txt for the same Middlebury resolution; do not resize manually.')
    if args.max_width < 0:
        p.error('--max-width must be nonnegative')
    scale = min(1.0, args.max_width / w0) if args.max_width else 1.0
    if scale < 1:
        w = max(1, int(round(w0 * scale)))
        h = max(1, int(round(h0 * scale)))
        left = cv2.resize(left, (w, h), interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, (w, h), interpolation=cv2.INTER_AREA)
    else:
        h, w = h0, w0
    sx, sy = w / w0, h / h0
    K0 = K0.copy(); K1 = K1.copy()
    K0[0, :] *= sx; K0[1, :] *= sy
    K1[0, :] *= sx; K1[1, :] *= sy
    doffs *= sx
    # The Middlebury 'perfect' views are already rectified. Do not apply
    # stereoRectify() with an unrelated monocular calibration or estimated pose.
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out / 'left_input.png'), left)
    cv2.imwrite(str(args.out / 'right_input.png'), right)
    cv2.imwrite(str(args.out / 'left_rectified.png'), left)
    cv2.imwrite(str(args.out / 'right_rectified.png'), right)
    overlay = np.concatenate((left, right), axis=1)
    for y in range(30, h, 50):
        cv2.line(overlay, (0, y), (2*w-1, y), (0, 255, 0), 1)
    cv2.imwrite(str(args.out / 'rectified_overlay_scanlines.png'), overlay)
    gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=5000)
    kp0, desc0 = sift.detectAndCompute(gray_l, None)
    kp1, desc1 = sift.detectAndCompute(gray_r, None)
    if desc0 is None or desc1 is None:
        p.error('SIFT did not find enough features in the stereo pair')
    candidate_pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc0, desc1, k=2)
    good = [m for pair in candidate_pairs if len(pair) == 2
            for m, n in [pair] if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        p.error(f'Only {len(good)} feature matches found; select a more textured pair')
    xy0 = np.float64([kp0[m.queryIdx].pt for m in good])
    xy1 = np.float64([kp1[m.trainIdx].pt for m in good])
    F, mask = cv2.findFundamentalMat(xy0, xy1, cv2.FM_RANSAC, 1.5, 0.999)
    if F is None or F.shape != (3, 3) or mask is None:
        p.error('Fundamental matrix estimation failed')
    inliers = mask.ravel().astype(bool)
    matches = [m for m, keep in zip(good, inliers) if keep]
    if len(matches) < 8:
        p.error('Insufficient RANSAC inlier matches')
    xy0, xy1 = xy0[inliers], xy1[inliers]
    cv2.imwrite(str(args.out / 'inlier_matches.png'), cv2.drawMatches(
        left, kp0, right, kp1, matches[:100], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS))
    one = np.ones((len(xy0), 1))
    x0 = np.hstack((xy0, one)); x1 = np.hstack((xy1, one))
    epi_lines = (F @ x0.T).T
    epi_error = np.abs(np.sum(x1 * epi_lines, axis=1)) / np.maximum(
        np.linalg.norm(epi_lines[:, :2], axis=1), 1e-12)
    if args.num_disparities is not None:
        num_disp = args.num_disparities
    else:
        num_disp = int(math.ceil(ndisp * sx / 16) * 16)
    if num_disp <= 0 or num_disp % 16 != 0:
        p.error('--num-disparities must be a positive multiple of 16')
    if num_disp + max(args.min_disparity, 0) >= w:
        p.error('Disparity search range is too wide for processed image. '
                'Increase --max-width or reduce --num-disparities.')
    block = 5
    sgbm = cv2.StereoSGBM_create(
        minDisparity=args.min_disparity, numDisparities=num_disp,
        blockSize=block, P1=8 * block * block, P2=32 * block * block,
        disp12MaxDiff=1, uniquenessRatio=8, speckleWindowSize=100,
        speckleRange=2)
    disp = sgbm.compute(gray_l, gray_r).astype(np.float32) / 16.0
    # SGBM's invalid sentinel equals minDisparity - 1, and could be negative.
    # Middlebury geometry uses Z = f * baseline / (disparity + doffs).
    depth_denom = disp + doffs
    valid = (np.isfinite(disp) & (disp > args.min_disparity - 1 + 1e-4)
             & (depth_denom > 1e-3))
    if np.count_nonzero(valid) < 100:
        p.error('Insufficient valid disparity pixels. Verify left/right order and calibration.')
    low, high = np.percentile(disp[valid], [2, 98])
    normalized = np.zeros((h, w), dtype=np.uint8)
    normalized[valid] = np.uint8(np.clip((disp[valid]-low)/max(high-low,1e-6)*255,0,255))
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    cv2.imwrite(str(args.out / 'disparity_normalized.png'), colored)
    np.save(args.out / 'disparity_pixels.npy', disp)
    # Metric reconstruction using the Middlebury baseline in millimetres.
    # Principal-point offset must be included even if images are rectified.
    yy, xx = np.indices((h, w), dtype=np.float64)
    Z = np.full((h, w), np.nan, np.float64)
    Z[valid] = K0[0, 0] * baseline / depth_denom[valid]
    X = (xx-K0[0, 2]) * Z / K0[0, 0]
    Y = (yy-K0[1, 2]) * Z / K0[1, 1]
    xyz = np.stack((X, Y, Z), axis=-1)
    stable = valid & np.isfinite(xyz).all(axis=-1) & (Z > 0)
    stable[:12, :] = False; stable[-12:, :] = False
    stable[:, :12] = False; stable[:, -12:] = False
    if np.count_nonzero(stable) < 100:
        p.error('Too few stable reconstructed pixels')
    near, far = np.percentile(Z[stable], [2, 98])
    stable &= (Z >= near) & (Z <= far)
    pts = xyz[stable]
    colors = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)[stable]
    rng = np.random.default_rng(843)
    if len(pts) > 20000:
        chosen = rng.choice(len(pts), 20000, replace=False)
        pts, colors = pts[chosen], colors[chosen]
    save_ply(args.out / 'point_cloud.ply', pts, colors)
    for elev, azim, filename in [(20, -70, 'point_cloud_angle1.png'),
                                 (35, 35, 'point_cloud_angle2.png')]:
        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.2,
                   c=colors / 255.0, rasterized=True)
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel('X (mm)'); ax.set_ylabel('Y (mm)'); ax.set_zlabel('Z (mm)')
        ax.set_title('Middlebury reconstructed point cloud')
        fig.tight_layout(); fig.savefig(args.out / filename, dpi=160); plt.close(fig)
    summary = {
        'dataset': 'Middlebury rectified stereo pair',
        'original_image_size': [w0, h0], 'processed_image_size': [w, h],
        'baseline_mm': baseline, 'focal_length_px_processed': float(K0[0, 0]),
        'doffs_px_processed': float(doffs),
        'candidate_ratio_matches': len(good), 'fundamental_inliers': len(matches),
        'mean_epipolar_point_to_line_error_px': float(np.mean(epi_error)),
        'estimated_F': F.tolist(),
        'valid_disparity_pixels': int(np.count_nonzero(valid)),
        'valid_disparity_percent': float(100 * np.mean(valid)),
        'disparity_5th_95th_px': np.percentile(disp[valid], [5, 95]).tolist(),
        'point_cloud_points_exported': len(pts),
        'reconstructed_depth_5th_95th_mm': np.percentile(pts[:, 2], [5, 95]).tolist(),
        'rectification': 'Already rectified Middlebury dataset; scanline visualization generated',
        'depth_formula': 'Z = focal_length_px * baseline_mm / (disparity_px + doffs_px)',
    }
    (args.out / 'results.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('Saved outputs:', args.out.resolve())
if __name__ == '__main__':
    main()
