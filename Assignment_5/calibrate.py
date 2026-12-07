# ============================================================
# Assignment 5 - Camera calibration and 3D reconstruction
# Part 1: Planar Chessboard Camera Calibration
# Name: Azman Nazim
# Date: 2026-12-01
# ============================================================
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
def images_in(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS) if folder.is_dir() else []
def main():
    parser = argparse.ArgumentParser(description='Planar chessboard camera calibration')
    parser.add_argument('--images', type=Path, default=ROOT/'calibration_images')
    parser.add_argument('--cols', type=int, default=9, help='Number of INNER corners horizontally')
    parser.add_argument('--rows', type=int, default=6, help='Number of INNER corners vertically')
    parser.add_argument('--square-mm', type=float, default=25.0, help='Physical square side length (mm)')
    parser.add_argument('--out', type=Path, default=ROOT/'outputs'/'calibration')
    args = parser.parse_args()
    if args.cols < 3 or args.rows < 3 or args.square_mm <= 0:
        parser.error('Valid positive square size and at least 3x3 inner corners required')
    args.out.mkdir(parents=True, exist_ok=True)
    paths = images_in(args.images)
    if not paths:
        parser.error(f'No calibration images in {args.images}. Add 10-15 photographs of the same chessboard.')
    obj = np.zeros((args.cols * args.rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square_mm
    objpoints, imgpoints, used = [], [], []
    size = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    for path in paths:
        im = cv2.imread(str(path))
        if im is None:
            print(f'Skip unreadable {path.name}')
            continue
        h, w = im.shape[:2]
        if size is None: size = (w, h)
        if size != (w, h):
            print(f'Skip {path.name}: resolution differs from first valid image')
            continue
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (args.cols, args.rows),
                            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not found:
            print(f'No corners detected: {path.name}')
            continue
        refined = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
        objpoints.append(obj.copy()); imgpoints.append(refined); used.append(path)
        overlay = im.copy()
        cv2.drawChessboardCorners(overlay, (args.cols, args.rows), refined, found)
        cv2.imwrite(str(args.out / f'corners_{path.stem}.png'), overlay)
        print(f'Detected corners: {path.name}')
    if len(used) < 3:
        parser.error(f'Only {len(used)} usable views; at least 3 needed, 10-15 recommended.')
    if len(used) < 10:
        print('WARNING: assignment requests 10-15 valid views for reliable calibration.')
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, size, None, None)
    # Euclidean distance in pixels averaged over every detected corner, per image and overall.
    errors, sums, total_count = [], 0., 0
    per_frame=[]
    for path, pts3d, pts2d, rv, tv in zip(used, objpoints, imgpoints, rvecs, tvecs):
        projected, _ = cv2.projectPoints(pts3d, rv, tv, K, dist)
        norms = np.linalg.norm(pts2d.reshape(-1,2) - projected.reshape(-1,2), axis=1)
        mean_err=float(np.mean(norms))
        per_frame.append({'file':path.name, 'mean_reprojection_error_px':mean_err, 'points':len(norms)})
        sums += float(np.sum(norms)); total_count += len(norms)
    mean_error = sums / total_count
    np.savez(str(args.out / 'calibration.npz'), K=K, dist=dist, image_size=np.asarray(size),
             rvecs=np.asarray(rvecs), tvecs=np.asarray(tvecs), square_mm=args.square_mm,
             cols=args.cols, rows=args.rows)
    for path in used[:2]:
        img=cv2.imread(str(path))
        newK, roi=cv2.getOptimalNewCameraMatrix(K,dist,size,1,size)
        undist=cv2.undistort(img,K,dist,None,newK)
        cv2.imwrite(str(args.out / f'undistorted_{path.stem}.png'), undist)
        cv2.imwrite(str(args.out / f'original_{path.stem}.png'), img)
    with open(args.out/'reprojection_errors.csv','w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=per_frame[0].keys());writer.writeheader();writer.writerows(per_frame)
    fig,ax=plt.subplots(figsize=(max(7,len(used)*.52),4))
    ax.bar(range(len(used)),[r['mean_reprojection_error_px'] for r in per_frame])
    ax.axhline(mean_error,color='red',linestyle='--',label=f'Mean (all corners): {mean_error:.3f} px')
    ax.set_xticks(range(len(used)),[p.stem for p in used],rotation=55,ha='right')
    ax.set_ylabel('Mean corner reprojection error (px)');ax.legend();fig.tight_layout()
    fig.savefig(args.out/'reprojection_errors.png',dpi=180);plt.close(fig)
    # Camera coordinates in the checkerboard's fixed world frame:
    # X_camera=R*X_world+t; center C=-R.T*t; camera axes in world = columns of R.T.
    fig=plt.figure(figsize=(8,6));ax=fig.add_subplot(111,projection='3d')
    sx=(args.cols-1)*args.square_mm; sy=(args.rows-1)*args.square_mm
    corners=np.array([[0,0,0],[sx,0,0],[sx,sy,0],[0,sy,0],[0,0,0]])
    ax.plot(*corners.T,color='black',lw=2,label='Calibration board')
    axis_length=max(sx,sy)*.14
    for idx,(rv,tv) in enumerate(zip(rvecs,tvecs)):
        R,_=cv2.Rodrigues(rv); center=(-R.T@tv).ravel(); axes=R.T
        ax.scatter(*center,s=15,color='tab:blue')
        ax.text(*center,str(idx+1),fontsize=7)
        for a,col in enumerate(['red','green','blue']):
            vec=axes[:,a]*axis_length
            ax.quiver(*center,*vec,color=col,arrow_length_ratio=.18)
    ax.set(xlabel='X (mm)',ylabel='Y (mm)',zlabel='Z (mm)',title='Camera poses relative to planar chessboard')
    fig.tight_layout();fig.savefig(args.out/'camera_poses.png',dpi=180);plt.close(fig)
    summary={'usable_views':len(used),'image_size_wh':size,'square_mm':args.square_mm,
             'inner_corners':[args.cols,args.rows],'K':K.tolist(),'distortion_opencv_k1_k2_p1_p2_k3':dist.ravel().tolist(),
             'opencv_rms_reprojection_px':float(rms),'mean_euclidean_reprojection_error_px':mean_error,
             'per_frame':per_frame,'rvecs':np.array(rvecs).reshape(-1,3).tolist(),
             'tvecs_mm':np.array(tvecs).reshape(-1,3).tolist()}
    (args.out/'results.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('\nK =\n',K,'\ndistortion [k1 k2 p1 p2 k3...] =',dist.ravel())
    print(f'OpenCV RMS = {rms:.4f} px; mean Euclidean corner error = {mean_error:.4f} px')
    print('Outputs:',args.out.resolve())
if __name__=='__main__': main()
