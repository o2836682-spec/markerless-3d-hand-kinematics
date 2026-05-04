#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
calibration.py

Three-camera stereo calibration from synchronised checkerboard videos.

Description (English):
    This script processes three synchronised checkerboard calibration videos and
    estimates per-camera intrinsic parameters (focal length, principal point,
    distortion coefficients) and pairwise extrinsic parameters (rotation R and
    translation T) between cameras A-B and A-C, using OpenCV's standard
    calibrateCamera and stereoCalibrate routines.

    The frame-selection step prefers temporally-co-occurring board detections in
    which the checkerboard is moving slowly, to reduce motion blur. The selected
    triplets are passed to stereoCalibrate with intrinsics fixed to the values
    obtained from the per-camera calibration step.

Output schema (.npz):
    mtx_A, mtx_B, mtx_C  : 3x3 intrinsic matrices
    dist_A, dist_B, dist_C : distortion coefficients
    R_AB, T_AB           : rotation and translation from camera A to camera B
    R_AC, T_AC           : rotation and translation from camera A to camera C

Reference:
    [Author et al.] (2026). Three-view synchronized smartphone workflow for
    markerless 3D reconstruction of reach-and-grasp kinematics in post-stroke
    hemiparesis. PLOS ONE.
    Protocol DOI: dx.doi.org/10.17504/protocols.io.[to be assigned]
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# --------------------------------------------------------------------------
# Default configuration (override via CLI arguments)
# --------------------------------------------------------------------------
DEFAULT_CHECKERBOARD = (10, 7)        # inner corners (cols, rows)
DEFAULT_SQUARE_SIZE_MM = 22.0
DEFAULT_TARGET_FRAMES = 30            # number of triplets used for stereo calibration
DEFAULT_TIME_TOLERANCE_S = 0.05       # max time gap between matching frames across cameras
SKIP_STEP = 2                         # process every Nth frame to speed up the scan


# --------------------------------------------------------------------------
# Per-camera frame analysis
# --------------------------------------------------------------------------
def analyze_video(
    video_path: str,
    checkerboard: Tuple[int, int],
) -> List[Dict]:
    """Scan a video and return frames in which the checkerboard is detected.

    Each returned record contains the time stamp, sub-pixel corner coordinates,
    a velocity proxy (mean per-corner displacement from the previous detected
    frame), and the grayscale frame shape.
    """
    print(f"[analyze_video] Scanning: {os.path.basename(video_path)}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH
             + cv2.CALIB_CB_FAST_CHECK
             + cv2.CALIB_CB_NORMALIZE_IMAGE)
    subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    frames_info: List[Dict] = []
    prev_corners: Optional[np.ndarray] = None
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Skip frames to speed up the scan
        if frame_idx % SKIP_STEP != 0:
            frame_idx += 1
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ret_corners, corners = cv2.findChessboardCorners(gray, checkerboard, flags)

        if ret_corners:
            corners_sub = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1), subpix_criteria
            )
            if prev_corners is not None:
                diff = np.linalg.norm(corners_sub - prev_corners, axis=2)
                velocity = float(np.mean(diff))
            else:
                velocity = 0.0

            frames_info.append({
                "time": frame_idx / fps,
                "corners": corners_sub,
                "velocity": velocity,
                "shape": gray.shape[::-1],   # (width, height)
            })
            prev_corners = corners_sub
        else:
            prev_corners = None

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  ... processed {frame_idx} frames")

    cap.release()
    print(f"  -> {len(frames_info)} candidate frames extracted "
          f"from {os.path.basename(video_path)}")
    return frames_info


# --------------------------------------------------------------------------
# Cross-camera triplet matching
# --------------------------------------------------------------------------
def find_best_triplets(
    data_a: List[Dict],
    data_b: List[Dict],
    data_c: List[Dict],
    top_k: int = DEFAULT_TARGET_FRAMES,
    time_tolerance_s: float = DEFAULT_TIME_TOLERANCE_S,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Pick the top_k frame triplets across the three videos with the lowest
    total checkerboard motion (least motion-blur surrogate)."""
    print("[find_best_triplets] Matching simultaneous low-velocity triplets ...")

    triplets: List[Dict] = []
    for fa in data_a:
        ta = fa["time"]
        cands_b = [f for f in data_b if abs(f["time"] - ta) < time_tolerance_s]
        if not cands_b:
            continue
        best_b = min(cands_b, key=lambda x: abs(x["time"] - ta))

        cands_c = [f for f in data_c if abs(f["time"] - ta) < time_tolerance_s]
        if not cands_c:
            continue
        best_c = min(cands_c, key=lambda x: abs(x["time"] - ta))

        score = fa["velocity"] + best_b["velocity"] + best_c["velocity"]
        triplets.append({
            "score": score,
            "corners_A": fa["corners"],
            "corners_B": best_b["corners"],
            "corners_C": best_c["corners"],
        })

    if not triplets:
        return [], [], []

    triplets.sort(key=lambda x: x["score"])
    selected = triplets[:top_k]
    print(f"  -> {len(triplets)} simultaneous triplets found; "
          f"selected {len(selected)} lowest-motion triplets")

    pts_a = [t["corners_A"] for t in selected]
    pts_b = [t["corners_B"] for t in selected]
    pts_c = [t["corners_C"] for t in selected]
    return pts_a, pts_b, pts_c


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------
def run_calibration(
    video_a: str,
    video_b: str,
    video_c: str,
    output_path: str,
    checkerboard: Tuple[int, int] = DEFAULT_CHECKERBOARD,
    square_size_mm: float = DEFAULT_SQUARE_SIZE_MM,
    target_frames: int = DEFAULT_TARGET_FRAMES,
) -> None:
    """Estimate intrinsics for each camera and pairwise (A-B, A-C) extrinsics
    from synchronised checkerboard videos and persist them to .npz."""
    print("=" * 72)
    print("Stereo calibration (3-camera adaptive frame selection)")
    print("=" * 72)

    raw_a = analyze_video(video_a, checkerboard)
    raw_b = analyze_video(video_b, checkerboard)
    raw_c = analyze_video(video_c, checkerboard)

    if not (raw_a and raw_b and raw_c):
        raise RuntimeError(
            "Checkerboard could not be detected in at least one of the videos. "
            "Re-record with better lighting and full-volume coverage."
        )

    img_shape = raw_a[0]["shape"]

    pts_a, pts_b, pts_c = find_best_triplets(
        raw_a, raw_b, raw_c, top_k=target_frames
    )
    if len(pts_a) < 10:
        raise RuntimeError(
            f"Only {len(pts_a)} synchronised triplets available "
            "(minimum 10 required). Re-record with greater overlap."
        )

    # 3D object points for one checkerboard view
    objp = np.zeros(
        (checkerboard[0] * checkerboard[1], 3), dtype=np.float32
    )
    objp[:, :2] = np.mgrid[0:checkerboard[0], 0:checkerboard[1]].T.reshape(-1, 2)
    objp *= square_size_mm
    objpoints = [objp] * len(pts_a)

    # Per-camera intrinsic calibration
    print("\n[calibrate_camera] Computing intrinsics per camera ...")
    rms_a, mtx_a, dist_a, _, _ = cv2.calibrateCamera(
        objpoints, pts_a, img_shape, None, None
    )
    rms_b, mtx_b, dist_b, _, _ = cv2.calibrateCamera(
        objpoints, pts_b, img_shape, None, None
    )
    rms_c, mtx_c, dist_c, _, _ = cv2.calibrateCamera(
        objpoints, pts_c, img_shape, None, None
    )

    # Pairwise stereo extrinsic calibration (intrinsics fixed)
    print("[stereo_calibrate] Computing pairwise extrinsics A-B and A-C ...")
    flags = cv2.CALIB_FIX_INTRINSIC
    rms_ab, _, _, _, _, R_AB, T_AB, _, _ = cv2.stereoCalibrate(
        objpoints, pts_a, pts_b, mtx_a, dist_a, mtx_b, dist_b, img_shape, flags=flags
    )
    rms_ac, _, _, _, _, R_AC, T_AC, _, _ = cv2.stereoCalibrate(
        objpoints, pts_a, pts_c, mtx_a, dist_a, mtx_c, dist_c, img_shape, flags=flags
    )

    print("\n" + "-" * 72)
    print("Calibration RMS reprojection error")
    print(f"  Camera A intrinsics : {rms_a:.4f} px")
    print(f"  Camera B intrinsics : {rms_b:.4f} px")
    print(f"  Camera C intrinsics : {rms_c:.4f} px")
    print(f"  Stereo A-B          : {rms_ab:.4f} px")
    print(f"  Stereo A-C          : {rms_ac:.4f} px")
    print("-" * 72)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    np.savez(
        output_path,
        mtx_A=mtx_a, dist_A=dist_a,
        mtx_B=mtx_b, dist_B=dist_b,
        mtx_C=mtx_c, dist_C=dist_c,
        R_AB=R_AB, T_AB=T_AB,
        R_AC=R_AC, T_AC=T_AC,
    )
    print(f"\n[done] Calibration saved to: {output_path}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Three-camera stereo calibration from synchronised checkerboard "
            "videos (S1 Protocol Step 2)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--video-a", required=True, help="Camera A calibration video")
    p.add_argument("--video-b", required=True, help="Camera B calibration video")
    p.add_argument("--video-c", required=True, help="Camera C calibration video")
    p.add_argument(
        "--output", required=True,
        help="Path to the output stereo calibration .npz file",
    )
    p.add_argument(
        "--checkerboard-cols", type=int, default=DEFAULT_CHECKERBOARD[0],
        help="Number of inner corners along the checkerboard width",
    )
    p.add_argument(
        "--checkerboard-rows", type=int, default=DEFAULT_CHECKERBOARD[1],
        help="Number of inner corners along the checkerboard height",
    )
    p.add_argument(
        "--square-size", type=float, default=DEFAULT_SQUARE_SIZE_MM,
        help="Checkerboard square size (mm)",
    )
    p.add_argument(
        "--target-frames", type=int, default=DEFAULT_TARGET_FRAMES,
        help="Number of frame triplets used for stereo calibration",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        run_calibration(
            video_a=args.video_a,
            video_b=args.video_b,
            video_c=args.video_c,
            output_path=args.output,
            checkerboard=(args.checkerboard_cols, args.checkerboard_rows),
            square_size_mm=args.square_size,
            target_frames=args.target_frames,
        )
    except (FileNotFoundError, RuntimeError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
