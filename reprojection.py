#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reprojection.py

Reprojection-error validation of the 3D reconstruction
with ±30 % working-distance sensitivity analysis.

Description (English):
    Validate the 3D reconstruction by re-projecting reconstructed 3D points to
    each contributing camera's image plane and computing the pixel-level
    Euclidean distance to the original MediaPipe 2D landmarks. The pixel-scale
    error is converted to millimetres using a working-distance estimate; a
    sensitivity analysis perturbs that estimate by ±30%.

    Two summary statistics are reported:
        - Raw   : all reprojections (pixel error in [0, ∞))
        - Inlier: reprojections with pixel error < 20 px (legacy thresholding,
                  reported for comparison with prior versions of the protocol)

Reference:
    [Author et al.] (2026). Three-view synchronized smartphone workflow for
    markerless 3D reconstruction of reach-and-grasp kinematics in post-stroke
    hemiparesis. PLOS ONE.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd


NUM_HAND_LANDMARKS = 21
INLIER_THRESHOLD_PX = 20.0
WORKING_DISTANCE_BASELINE_MULTIPLIER = 2.0
DEFAULT_SENSITIVITY_RATIOS = (0.70, 0.85, 1.00, 1.15, 1.30)


# --------------------------------------------------------------------------
# Calibration loading and projection
# --------------------------------------------------------------------------
def load_calibration(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Calibration file not found: {path}")
    data = np.load(path)
    K_A, D_A = data["mtx_A"], data["dist_A"]
    K_B, D_B = data["mtx_B"], data["dist_B"]
    P_A = K_A @ np.hstack((np.eye(3), np.zeros((3, 1))))
    P_B = K_B @ np.hstack((data["R_AB"], data["T_AB"]))
    K_C, D_C, P_C = None, None, None
    if "R_AC" in data.files:
        K_C, D_C = data["mtx_C"], data["dist_C"]
        P_C = K_C @ np.hstack((data["R_AC"], data["T_AC"]))
    return data, {"A": (K_A, D_A, P_A),
                  "B": (K_B, D_B, P_B),
                  "C": (K_C, D_C, P_C)}


def project_point(
    X3d, K: np.ndarray, D: np.ndarray, R: np.ndarray, T: np.ndarray
) -> Tuple[float, float]:
    """Project a 3D point through the camera (K, D, R, T) using cv2.projectPoints."""
    if np.any(np.isnan(X3d)):
        return np.nan, np.nan
    pts_3d = np.array([X3d], dtype=np.float32)
    pts_2d, _ = cv2.projectPoints(pts_3d, R, T, K, D)
    u, v = pts_2d[0][0]
    return float(u), float(v)


def get_pixel_point_full(
    row: pd.Series, lm_id: int, width: int = 1920, height: int = 1080
) -> Tuple[float, float]:
    """Return the (x, y) pixel coordinate of landmark <lm_id>, or (NaN, NaN)
    if missing."""
    cols_x = [f"x_{lm_id}", f"landmark{lm_id}_x", f"left_landmark{lm_id}_x"]
    cols_y = [f"y_{lm_id}", f"landmark{lm_id}_y", f"left_landmark{lm_id}_y"]
    for cx, cy in zip(cols_x, cols_y):
        if cx in row and cy in row:
            val_x = row[cx]
            if not np.isnan(val_x):
                vx = val_x * width if val_x <= 1.0 else val_x
                vy_raw = row[cy]
                vy = vy_raw * height if vy_raw <= 1.0 else vy_raw
                return float(vx), float(vy)
    return np.nan, np.nan


# --------------------------------------------------------------------------
# Working-distance estimation
# --------------------------------------------------------------------------
def estimate_working_distance(
    df_3d: pd.DataFrame, calib_data, focal_px: float
) -> Tuple[float, float, str]:
    """Return (working_distance_mm, mm_per_px, source_label).

    Preferred source: mean reconstructed Z over the wrist (0), index MCP (5),
    and middle MCP (9) landmarks (matches the Methods description).
    Fallback: 2.0× the A-B baseline (matches the Step-7 assumption).
    """
    z_cols = [f"z_{i}" for i in (0, 5, 9)]
    mean_z_actual = float(np.nanmean(df_3d[z_cols].values))
    if np.isfinite(mean_z_actual) and mean_z_actual > 0:
        return mean_z_actual, mean_z_actual / focal_px, "measured (3D Z mean)"

    baseline_AB = float(np.linalg.norm(calib_data["T_AB"]))
    z = baseline_AB * WORKING_DISTANCE_BASELINE_MULTIPLIER
    return z, z / focal_px, f"baseline×{WORKING_DISTANCE_BASELINE_MULTIPLIER} (fallback)"


# --------------------------------------------------------------------------
# Per-frame reprojection-error computation
# --------------------------------------------------------------------------
def align_2d_csv(
    csv_path: str, sync_offset: float, common_time: np.ndarray
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    t_col = next(c for c in df.columns if "time" in c or "Time" in c)
    df["t_sync"] = df[t_col] - sync_offset
    df = df.sort_values("t_sync").drop_duplicates("t_sync").set_index("t_sync")
    df_num = df.select_dtypes(include=[np.number])
    return df_num.reindex(df_num.index.union(common_time)).interpolate("index").reindex(common_time).reset_index()


def compute_errors(
    df_3d: pd.DataFrame,
    dfs: Dict[str, pd.DataFrame],
    cam_params: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    common_time: np.ndarray,
) -> Tuple[List[float], List[float]]:
    """Return raw_errors (px) and inlier_errors (px < 20)."""
    raw_errors: List[float] = []
    inlier_errors: List[float] = []

    for i in range(len(common_time)):
        row_3d = df_3d.iloc[i]
        for lm in range(NUM_HAND_LANDMARKS):
            X = row_3d.get(f"x_{lm}")
            Y = row_3d.get(f"y_{lm}")
            Z = row_3d.get(f"z_{lm}")
            if pd.isna(X):
                continue
            X3d = [X, Y, Z]
            for name in ("A", "B", "C"):
                if cam_params[name][0] is None:
                    continue
                u_obs, v_obs = get_pixel_point_full(dfs[name].iloc[i], lm)
                if np.isnan(u_obs):
                    continue
                K, D, rvec, tvec = cam_params[name]
                u_proj, v_proj = project_point(X3d, K, D, rvec, tvec)
                if np.isnan(u_proj):
                    continue
                d = float(np.sqrt((u_proj - u_obs) ** 2 + (v_proj - v_obs) ** 2))
                raw_errors.append(d)
                if d < INLIER_THRESHOLD_PX:
                    inlier_errors.append(d)
    return raw_errors, inlier_errors


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def run_reprojection(
    csv_3d: str,
    csv_a: str, csv_b: str, csv_c: str,
    calib_path: str,
    sync_a: float, sync_b: float, sync_c: float,
    output_report_path: Optional[str] = None,
) -> None:
    print("=" * 72)
    print("Reprojection-error validation (Step 8) — internal-consistency metric")
    print("=" * 72)

    # 1. Load 3D CSV
    df_3d = pd.read_csv(csv_3d).apply(pd.to_numeric, errors="coerce")

    # 2. Load calibration and prepare per-camera (K, D, rvec, tvec)
    calib_data, cams = load_calibration(calib_path)
    rvec_A, _ = cv2.Rodrigues(np.eye(3))
    tvec_A = np.zeros((3, 1))
    rvec_B, _ = cv2.Rodrigues(calib_data["R_AB"])
    tvec_B = calib_data["T_AB"]
    if "R_AC" in calib_data.files:
        rvec_C, _ = cv2.Rodrigues(calib_data["R_AC"])
        tvec_C = calib_data["T_AC"]
    else:
        rvec_C, tvec_C = None, None

    cam_params = {
        "A": (cams["A"][0], cams["A"][1], rvec_A, tvec_A),
        "B": (cams["B"][0], cams["B"][1], rvec_B, tvec_B),
        "C": (cams["C"][0], cams["C"][1], rvec_C, tvec_C),
    }

    # 3. Working distance + mm_per_px
    focal_px = float((cams["A"][0][0, 0] + cams["A"][0][1, 1]) / 2.0)
    base_z, mm_per_px, source = estimate_working_distance(df_3d, calib_data, focal_px)
    print(
        f"[mm_per_px] working distance = {base_z:.1f} mm  "
        f"({source})  →  mm_per_px = {mm_per_px:.4f}"
    )

    # 4. Resample 2D CSVs onto df_3d's time grid
    common_time = df_3d["time"].values
    dfs = {
        "A": align_2d_csv(csv_a, sync_a, common_time),
        "B": align_2d_csv(csv_b, sync_b, common_time),
        "C": align_2d_csv(csv_c, sync_c, common_time),
    }

    # 5. Compute pixel-level reprojection errors
    raw_errs, inlier_errs = compute_errors(df_3d, dfs, cam_params, common_time)
    if not raw_errs:
        raise RuntimeError("No reprojection errors computed; check inputs.")

    mean_raw_px = float(np.mean(raw_errs))
    max_raw_px = float(np.max(raw_errs))
    mean_inlier_px = float(np.mean(inlier_errs)) if inlier_errs else float("nan")

    # 6. Print result
    print("\n" + "=" * 72)
    print("Reprojection error (internal consistency)")
    print("=" * 72)
    print(f"  Raw  — mean : {mean_raw_px * mm_per_px:.2f} mm  ({mean_raw_px:.2f} px)")
    print(f"  Raw  — max  : {max_raw_px * mm_per_px:.2f} mm")
    print(f"  Inlier (<{INLIER_THRESHOLD_PX:.0f} px) — mean : "
          f"{mean_inlier_px * mm_per_px:.2f} mm")
    print("\n[Sensitivity analysis] effect of working-distance assumption (±30 %)")
    print("  ratio   distance(mm)   mm/px    Raw mean (mm)")
    rows_for_report = []
    for ratio in DEFAULT_SENSITIVITY_RATIOS:
        z_test = base_z * ratio
        mpp_test = z_test / focal_px
        err_mm_test = mean_raw_px * mpp_test
        marker = "  <-- nominal" if abs(ratio - 1.0) < 1e-6 else ""
        line = (f"  x{ratio:.2f}   {z_test:7.0f}     {mpp_test:.4f}   "
                f"{err_mm_test:.2f}{marker}")
        print(line)
        rows_for_report.append((ratio, z_test, mpp_test, err_mm_test))

    # 7. Save text report
    if output_report_path is None:
        output_report_path = os.path.join(
            os.path.dirname(os.path.abspath(csv_a)),
            "Reprojection_Analysis_Report.txt",
        )
    os.makedirs(
        os.path.dirname(os.path.abspath(output_report_path)) or ".", exist_ok=True
    )
    with open(output_report_path, "w", encoding="utf-8") as f:
        f.write("Reprojection error report (S1 Protocol Step 8)\n")
        f.write("=" * 72 + "\n")
        f.write(f"Working distance source : {source}\n")
        f.write(f"Working distance        : {base_z:.1f} mm\n")
        f.write(f"Focal length (px)       : {focal_px:.1f}\n")
        f.write(f"mm_per_px               : {mm_per_px:.4f}\n\n")
        f.write(
            f"Raw reprojection error  — mean : "
            f"{mean_raw_px * mm_per_px:.2f} mm "
            f"({mean_raw_px:.2f} px)\n"
        )
        f.write(f"Raw reprojection error  — max  : {max_raw_px * mm_per_px:.2f} mm\n")
        f.write(
            f"Inlier (<{INLIER_THRESHOLD_PX:.0f} px) reprojection error — mean : "
            f"{mean_inlier_px * mm_per_px:.2f} mm\n\n"
        )
        f.write("Sensitivity analysis (±30 % working distance)\n")
        f.write(f"{'ratio':>6}  {'distance(mm)':>12}  {'mm/px':>8}  "
                f"{'Raw mean (mm)':>14}\n")
        for ratio, z_test, mpp_test, err_mm_test in rows_for_report:
            marker = "  <-- nominal" if abs(ratio - 1.0) < 1e-6 else ""
            f.write(
                f"  x{ratio:.2f}  {z_test:12.0f}  {mpp_test:8.4f}  "
                f"{err_mm_test:14.2f}{marker}\n"
            )
        f.write(
            "\nNote on circular validation:\n"
            "  The reprojection-error threshold (<10 mm) is also used as a\n"
            "  constraint gate in Step 7 (3D reconstruction) and as the\n"
            "  sort key among two-camera fallback candidates. The values\n"
            "  reported here therefore characterise internal geometric\n"
            "  consistency rather than independent accuracy. See the\n"
            "  Limitations section of the manuscript.\n"
        )

    print(f"\n[done] Report saved to: {output_report_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Reprojection-error validation with ±30 % working-distance "
            "sensitivity analysis (S1 Protocol Step 8)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--csv-3d", required=True,
                   help="3D coordinate CSV (Unfiltered_Raw.csv from Step 7)")
    p.add_argument("--csv-a", required=True, help="Camera A 2D landmark CSV")
    p.add_argument("--csv-b", required=True, help="Camera B 2D landmark CSV")
    p.add_argument("--csv-c", required=True, help="Camera C 2D landmark CSV")
    p.add_argument("--calib", required=True, help="Stereo calibration .npz")
    p.add_argument("--sync-a", type=float, required=True)
    p.add_argument("--sync-b", type=float, required=True)
    p.add_argument("--sync-c", type=float, required=True)
    p.add_argument("--output-report",
                   help=("Output text report path "
                         "(default: <csv-a-dir>/Reprojection_Analysis_Report.txt)"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        run_reprojection(
            csv_3d=args.csv_3d,
            csv_a=args.csv_a, csv_b=args.csv_b, csv_c=args.csv_c,
            calib_path=args.calib,
            sync_a=args.sync_a, sync_b=args.sync_b, sync_c=args.sync_c,
            output_report_path=args.output_report,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
