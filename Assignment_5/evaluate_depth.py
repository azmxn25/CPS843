# ============================================================
# Assignment 5 - Camera calibration and 3D reconstruction
# Part 2b: Depth evaluation on Middlebury Adirondack-perfect
# Name: Azman Nazim
# Date: 2026-12-01
# ============================================================
import json
import sys
from pathlib import Path
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parent
GT_PATH = ROOT / 'stereo_images' / 'disp0.pfm'
PRED_PATH = ROOT / 'outputs' / 'stereo' / 'disparity_pixels.npy'
CALIB_PATH = ROOT / 'stereo_images' / 'calib.txt'
OUTPUT = ROOT / 'outputs' / 'stereo'
def read_pfm(path):
    """Read Middlebury PFM (floating-point image, bottom-up rows)."""
    with path.open('rb') as f:
        header = f.readline().decode('ascii').strip()
        if header not in ('Pf', 'PF'):
            raise ValueError('Not a PFM image')
        size_line = f.readline().decode('ascii').strip()
        while size_line.startswith('#'):
            size_line = f.readline().decode('ascii').strip()
        w, h = map(int, size_line.split())
        scale = float(f.readline().decode('ascii').strip())
        dtype = '<f4' if scale < 0 else '>f4'
        count = w * h * (3 if header == 'PF' else 1)
        data = np.fromfile(f, dtype=dtype, count=count)
        if data.size != count:
            raise ValueError('PFM pixel data is incomplete')
        shape = (h, w, 3) if header == 'PF' else (h, w)
        return np.flipud(data.reshape(shape)).astype(np.float32)
def read_calibration(path):
    d = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if '=' in line:
            k, v = line.split('=', 1)
            d[k.strip()] = v.strip()
    f = float(d['cam0'].strip('[]').split(';')[0].split()[0])
    return (f, float(d['baseline']), float(d['doffs']),
            int(d['width']), int(d['height']))
def main():
    for p in [GT_PATH, PRED_PATH, CALIB_PATH]:
        if not p.is_file():
            sys.exit(f'Missing: {p}')
    gt_native = read_pfm(GT_PATH)
    pred = np.load(PRED_PATH).astype(np.float32)
    if pred.ndim != 2 or gt_native.ndim != 2:
        sys.exit('Expected single-channel disparity maps')
    focal, baseline, doffs, original_w, original_h = read_calibration(CALIB_PATH)
    if gt_native.shape != (original_h, original_w):
        sys.exit(f'GT resolution {gt_native.shape} does not match calib.txt')
    h, w = pred.shape
    scale_x = w / original_w
    focal_scaled = focal * scale_x
    doffs_scaled = doffs * scale_x
    # Resize reference image spatially AND convert full-res disparities to pixels
    # at the processed resolution. Use nearest for reference validity boundaries.
    gt_valid_native = np.isfinite(gt_native) & (gt_native > 0)
    gt_safe = np.where(gt_valid_native, gt_native, 0).astype(np.float32)
    gt = cv2.resize(gt_safe, (w, h), interpolation=cv2.INTER_NEAREST) * scale_x
    gt_valid = cv2.resize(gt_valid_native.astype(np.uint8), (w, h),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
    # SGBM with minDisparity=0 reports invalid pixels as -1. Some valid disparities
    # may be zero. Use the same validity convention as the stereo script.
    pred_valid = np.isfinite(pred) & (pred > -1 + 1e-4)
    common = (gt_valid & pred_valid & (gt + doffs_scaled > 0)
              & (pred + doffs_scaled > 0))
    count = int(common.sum())
    if count < 100:
        sys.exit('Not enough common valid reference/predicted pixels')
    delta = pred[common].astype(np.float64) - gt[common].astype(np.float64)
    abs_delta = np.abs(delta)
    depth_pred = (focal_scaled * baseline /
                  (pred[common].astype(np.float64) + doffs_scaled))
    depth_gt = (focal_scaled * baseline /
                (gt[common].astype(np.float64) + doffs_scaled))
    depth_delta = depth_pred - depth_gt
    metrics = {
        'dataset': 'Middlebury Adirondack-perfect (left-view GT disp0.pfm)',
        'processed_resolution_wh': [w, h],
        'evaluated_common_valid_pixels': count,
        'ground_truth_valid_pixels': int(gt_valid.sum()),
        'coverage_of_gt_valid_percent': float(100 * count / max(gt_valid.sum(), 1)),
        'disparity_mae_px': float(np.mean(abs_delta)),
        'disparity_rmse_px': float(np.sqrt(np.mean(delta ** 2))),
        'bad_1px_percent': float(100 * np.mean(abs_delta > 1.0)),
        'bad_2px_percent': float(100 * np.mean(abs_delta > 2.0)),
        'bad_4px_percent': float(100 * np.mean(abs_delta > 4.0)),
        'depth_mae_mm': float(np.mean(np.abs(depth_delta))),
        'depth_rmse_mm': float(np.sqrt(np.mean(depth_delta ** 2))),
        'depth_bias_mm': float(np.mean(depth_delta)),
        'notes': ('Errors are measured on pixels valid in both estimated and GT '
                  'disparities; GT disparity was scaled to processed resolution. '
                  'These are benchmark-based errors, not physical tape-measure validation.')
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'accuracy_metrics.json').write_text(json.dumps(metrics, indent=2),
                                                   encoding='utf-8')
    # Visualize per-pixel absolute disparity error. Unscored pixels appear black.
    err_map = np.zeros((h, w), np.uint8)
    err_map[common] = np.uint8(np.clip(abs_delta / 5.0 * 255, 0, 255))
    colored = cv2.applyColorMap(err_map, cv2.COLORMAP_TURBO)
    colored[~common] = 0
    cv2.imwrite(str(OUTPUT / 'disparity_absolute_error.png'), colored)
    print(json.dumps(metrics, indent=2))
    print('Saved:', OUTPUT / 'accuracy_metrics.json')
    print('Saved:', OUTPUT / 'disparity_absolute_error.png')
if __name__ == '__main__':
    main()
