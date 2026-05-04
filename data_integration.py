#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
data_integration.py

Three-dimensional hand landmark reconstruction by Direct Linear Transformation
with three-camera primary triangulation and two-camera fallback.

Description (English):
    For each synchronised frame and each of the 21 hand landmarks, this script
    attempts the three-camera (ABC) primary reconstruction first. The candidate
    is screened against (i) anatomical bone length within [10.0, 80.0] mm and
    (ii) mean reprojection error below 10.0 mm. When the ABC candidate fails
    the screen, the algorithm falls back to the two-camera combination
    (AB, AC, or BC) with the lowest reprojection error among those that pass
    the same two constraints. Frames for which no combination is eligible are
    classified as rescue frames: the Raw dataset keeps the best-available
    coordinate; the Strict dataset assigns NaN.

    The script writes the four 3D coordinate CSV files plus
    Valid_Frame_Rate.csv, which reports the accepted-frame rate for each of the
    21 landmarks.

    The implementation key is the sort order on line ~210:
        valid_candidates.sort(key=lambda x: (-x['n'], x['err']))
    where the negative camera count is the primary key (descending) and the
    reprojection error is the secondary key (ascending). This yields the
    hierarchical 3-camera-then-2-camera selection described above.

Reference:
    [Author et al.] (2026). Three-view synchronized smartphone workflow for
    markerless 3D reconstruction of reach-and-grasp kinematics in post-stroke
    hemiparesis. PLOS ONE.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import signal


# --------------------------------------------------------------------------
# Constants — match the values reported in the manuscript
# --------------------------------------------------------------------------
THRESH_ANATOMICAL_MIN_MM = 10.0
THRESH_ANATOMICAL_MAX_MM = 80.0
THRESH_REPROJ_MM = 10.0
TARGET_FPS = 30.0
DEFAULT_FILTER_CUTOFF_HZ = 6.0    # for Route B (kinematic / reliability analyses)

# Working-distance assumption used for the mm_per_px conversion
WORKING_DISTANCE_BASELINE_MULTIPLIER = 2.0
NUM_HAND_LANDMARKS = 21

CAMERA_SUBSETS: List[List[str]] = [
    ["A", "B", "C"],          # Tier 1 — primary (3-camera)
    ["A", "B"],               # Tier 2 — fallback combinations (2-camera)
    ["B", "C"],
    ["A", "C"],
]


# --------------------------------------------------------------------------
# Calibration loading
# --------------------------------------------------------------------------
def load_calibration(path: str) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], float]:
    """Return per-camera (intrinsics, projection matrix) and average focal length
    in pixels."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Calibration file not found: {path}")
    data = np.load(path)

    K_A = data["mtx_A"]
    P_A = K_A @ np.hstack((np.eye(3), np.zeros((3, 1))))
    K_B = data["mtx_B"]
    P_B = K_B @ np.hstack((data["R_AB"], data["T_AB"]))

    cams: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "A": (K_A, P_A),
        "B": (K_B, P_B),
    }
    if "R_AC" in data.files:
        K_C = data["mtx_C"]
        P_C = K_C @ np.hstack((data["R_AC"], data["T_AC"]))
        cams["C"] = (K_C, P_C)

    focal_px = float((K_A[0, 0] + K_A[1, 1]) / 2.0)
    return cams, focal_px


def working_distance_mm_per_px(
    calib_data: np.lib.npyio.NpzFile, focal_px: float
) -> Tuple[float, float]:
    """Return (working_distance_mm, mm_per_px) using baseline×2.0 assumption.

    The pixel-to-millimetre conversion depends on a working-distance estimate.
    We use 2.0× the A-B baseline (an empirically reasonable assumption for the
    bedside reach-and-grasp setup). The sensitivity of this assumption is
    quantified in reprojection.py via a ±30% sensitivity analysis.
    """
    baseline_AB = float(np.linalg.norm(calib_data["T_AB"]))
    working_distance_mm = baseline_AB * WORKING_DISTANCE_BASELINE_MULTIPLIER
    mm_per_px = working_distance_mm / focal_px
    return working_distance_mm, mm_per_px


# --------------------------------------------------------------------------
# 2D landmark extraction utility
# --------------------------------------------------------------------------
def get_pixel_point_full(
    row: pd.Series, lm_id: int, width: int = 1920, height: int = 1080,
) -> Tuple[float, float]:
    """Extract the (x, y) pixel coordinate of landmark <lm_id> from a CSV row.
    Returns (NaN, NaN) if the landmark is missing or stored under no recognised
    column name pattern."""
    patterns = [
        f"landmark{lm_id}",
        f"left_landmark{lm_id}",
        f"right_landmark{lm_id}",
        f"x_{lm_id}",
    ]
    for p in patterns:
        if p == f"x_{lm_id}":
            cx, cy = f"x_{lm_id}", f"y_{lm_id}"
        else:
            cx, cy = f"{p}_x", f"{p}_y"
        if cx in row and cy in row:
            val_x = row[cx]
            if not np.isnan(val_x):
                vx = val_x * width if val_x <= 1.0 else val_x
                vy_raw = row[cy]
                vy = vy_raw * height if vy_raw <= 1.0 else vy_raw
                return float(vx), float(vy)
    return np.nan, np.nan


# --------------------------------------------------------------------------
# Triangulation
# --------------------------------------------------------------------------
def triangulate_subset(
    subset_keys: Sequence[str],
    cams: Dict[str, Tuple[np.ndarray, np.ndarray]],
    row_data: Dict[str, pd.Series],
    lm_id: int,
    mm_per_px: float,
) -> Tuple[Optional[np.ndarray], float]:
    """DLT-triangulate landmark <lm_id> from the cameras in <subset_keys>.

    Returns (X3d, mean_reproj_error_mm). When fewer than two cameras have a
    valid 2D point for this landmark, returns (None, 999.9).
    """
    pts = []
    projs = []
    for k in subset_keys:
        pt = get_pixel_point_full(row_data[k], lm_id)
        if not np.isnan(pt[0]):
            pts.append(pt)
            projs.append(cams[k][1])

    if len(pts) < 2:
        return None, 999.9

    # DLT triangulation by SVD on the 2N x 4 system A X = 0
    A = []
    for (x, y), P in zip(pts, projs):
        A.append(x * P[2, :] - P[0, :])
        A.append(y * P[2, :] - P[1, :])
    _, _, Vt = np.linalg.svd(np.array(A))
    X3d = Vt[-1][:3] / Vt[-1][3]

    # Reprojection error (in pixels then converted to mm)
    reproj_errs = []
    X4 = np.append(X3d, 1.0)
    for (u_obs, v_obs), P in zip(pts, projs):
        x_proj = P @ X4
        x_proj /= x_proj[2]
        reproj_errs.append(
            np.sqrt((x_proj[0] - u_obs) ** 2 + (x_proj[1] - v_obs) ** 2)
        )

    mean_err_mm = float(np.mean(reproj_errs)) * mm_per_px
    return X3d.astype(float), mean_err_mm


def calc_bone_len(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))


# --------------------------------------------------------------------------
# Filtering — preserves NaN positions for Strict route
# --------------------------------------------------------------------------
def filter_data(
    data: np.ndarray, cutoff_hz: float, fs: float = TARGET_FPS,
    restore_nan: bool = False,
) -> np.ndarray:
    """Apply a 4th-order zero-lag Butterworth low-pass filter.

    When restore_nan=True, the original NaN positions are restored after
    filtering. This is the Strict-route behaviour: rescue frames flagged
    upstream remain NaN through the filter step so that downstream segment-
    length and reliability analyses see the same exclusion pattern as the
    reconstruction step.
    """
    b, a = signal.butter(4, cutoff_hz / (0.5 * fs), btype="low")
    s = pd.Series(data)
    nan_mask = s.isna()
    s_interp = s.interpolate(limit_direction="both")
    if s_interp.notna().all():
        filtered = signal.filtfilt(b, a, s_interp)
        if restore_nan:
            filtered[nan_mask.values] = np.nan
        return filtered
    return data


# --------------------------------------------------------------------------
# CSV resampling onto the common 30 fps grid
# --------------------------------------------------------------------------
def load_and_align(
    csv_path: str, sync_offset_s: float, common_time: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, str]:
    df = pd.read_csv(csv_path)
    t_col = next((c for c in df.columns if "time" in c or "Time" in c), None)
    if t_col is None:
        raise ValueError(f"CSV is missing a time column: {csv_path}")
    for col in df.columns:
        if col != t_col:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["t_sync"] = df[t_col] - sync_offset_s
    return df, t_col


def resample_to_grid(df: pd.DataFrame, common_time: np.ndarray) -> pd.DataFrame:
    df = df.sort_values("t_sync").drop_duplicates("t_sync").set_index("t_sync")
    df_num = df.select_dtypes(include=[np.number])
    union_index = df_num.index.union(common_time)
    df_interp = df_num.reindex(union_index).interpolate(method="index")
    return df_interp.reindex(common_time).reset_index()


# --------------------------------------------------------------------------
# Per-frame combination selection — the algorithmic core
# --------------------------------------------------------------------------
def select_best_combination(
    common_time: np.ndarray,
    dfs: Dict[str, pd.DataFrame],
    cams: Dict[str, Tuple[np.ndarray, np.ndarray]],
    mm_per_px: float,
) -> Tuple[List[Dict], List[Dict], List[str]]:
    """Run the hierarchical 3-camera-primary + 2-camera-fallback selection."""
    print("[selection] Running per-frame hierarchical selection ...")

    results_raw_list: List[Dict] = []
    results_strict_list: List[Dict] = []
    selection_log: List[str] = []

    for i in range(len(common_time)):
        row_data = {k: dfs[k].iloc[i] for k in dfs}
        all_calculated: List[Dict] = []
        valid_candidates: List[Dict] = []

        for subset in CAMERA_SUBSETS:
            # Skip the subset if any contributing camera has no landmark 5
            missing = any(
                np.isnan(get_pixel_point_full(row_data[k], 5)[0])
                for k in subset
            )
            if missing:
                continue

            frame_errs: List[float] = []
            subset_x3d: Dict[int, np.ndarray] = {}
            for lm in range(NUM_HAND_LANDMARKS):
                X3d, err = triangulate_subset(
                    subset, cams, row_data, lm, mm_per_px
                )
                if X3d is not None:
                    subset_x3d[lm] = X3d
                    frame_errs.append(err)

            # Bone length used for the anatomical constraint:
            #   landmark 5 = index MCP, landmark 6 = index PIP joint
            #   (proximal phalanx of the index finger)
            if 5 in subset_x3d and 6 in subset_x3d:
                bone_len = calc_bone_len(subset_x3d[5], subset_x3d[6])
                mean_err = float(np.mean(frame_errs))
                info = {
                    "subset": subset,
                    "n": len(subset),
                    "err": mean_err,
                    "data": subset_x3d,
                    "bone": bone_len,
                }
                all_calculated.append(info)

                if (
                    THRESH_ANATOMICAL_MIN_MM < bone_len < THRESH_ANATOMICAL_MAX_MM
                    and mean_err < THRESH_REPROJ_MM
                ):
                    valid_candidates.append(info)

        # ----------------------------------------------------------
        # Hierarchical sort: primary key = -n (camera count, descending),
        # secondary key = err (reprojection error, ascending).
        # This is the rule that implements 3-camera-primary +
        # 2-camera-fallback. DO NOT change the sort key here without also
        # updating the manuscript Methods and the protocol Step 7.
        # ----------------------------------------------------------
        best: Optional[Dict] = None
        is_salvaged = False
        if valid_candidates:
            valid_candidates.sort(key=lambda x: (-x["n"], x["err"]))
            best = valid_candidates[0]
            selection_log.append("".join(best["subset"]))
        elif all_calculated:
            all_calculated.sort(key=lambda x: x["err"])
            best = all_calculated[0]
            selection_log.append("".join(best["subset"]) + "*")
            is_salvaged = True
        else:
            selection_log.append("NaN")

        # Build per-frame output rows
        row_raw = {"time": common_time[i]}
        row_strict = {"time": common_time[i]}

        if best is None:
            for lm in range(NUM_HAND_LANDMARKS):
                for tgt in (row_raw, row_strict):
                    tgt[f"x_{lm}"] = np.nan
                    tgt[f"y_{lm}"] = np.nan
                    tgt[f"z_{lm}"] = np.nan
        else:
            for lm in range(NUM_HAND_LANDMARKS):
                if lm in best["data"]:
                    val = best["data"][lm]
                    row_raw[f"x_{lm}"], row_raw[f"y_{lm}"], row_raw[f"z_{lm}"] = val
                    if is_salvaged:
                        row_strict[f"x_{lm}"] = np.nan
                        row_strict[f"y_{lm}"] = np.nan
                        row_strict[f"z_{lm}"] = np.nan
                    else:
                        row_strict[f"x_{lm}"], row_strict[f"y_{lm}"], row_strict[f"z_{lm}"] = val
                else:
                    for tgt in (row_raw, row_strict):
                        tgt[f"x_{lm}"] = np.nan
                        tgt[f"y_{lm}"] = np.nan
                        tgt[f"z_{lm}"] = np.nan

        results_raw_list.append(row_raw)
        results_strict_list.append(row_strict)

    return results_raw_list, results_strict_list, selection_log


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------
def run_data_integration(
    csv_a: str, csv_b: str, csv_c: str,
    calib_path: str,
    sync_a: float, sync_b: float, sync_c: float,
    output_dir: Optional[str] = None,
    filter_cutoff_hz: float = DEFAULT_FILTER_CUTOFF_HZ,
) -> None:
    """Top-level orchestrator producing the four output CSVs."""
    print("=" * 72)
    print("3D reconstruction with three-camera primary + two-camera fallback")
    print("=" * 72)

    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(csv_a))
    os.makedirs(output_dir, exist_ok=True)

    cams, focal_px = load_calibration(calib_path)
    calib_data = np.load(calib_path)
    working_distance_mm, mm_per_px = working_distance_mm_per_px(calib_data, focal_px)
    print(
        f"[calibration] focal = {focal_px:.1f} px; "
        f"working distance assumed = {working_distance_mm:.1f} mm "
        f"(baseline×{WORKING_DISTANCE_BASELINE_MULTIPLIER}); "
        f"mm_per_px = {mm_per_px:.4f}"
    )

    # Load and synchronise per-camera CSVs
    df_a, _ = load_and_align(csv_a, sync_a)
    df_b, _ = load_and_align(csv_b, sync_b)
    df_c, _ = load_and_align(csv_c, sync_c)

    # Build the common 30 fps time grid spanning the overlap
    common_time = np.arange(
        max(df_a["t_sync"].min(), df_b["t_sync"].min(), df_c["t_sync"].min()),
        min(df_a["t_sync"].max(), df_b["t_sync"].max(), df_c["t_sync"].max()),
        1.0 / TARGET_FPS,
    )
    print(f"[grid] common_time spans {len(common_time)} samples at {TARGET_FPS} fps")

    dfs = {
        "A": resample_to_grid(df_a, common_time),
        "B": resample_to_grid(df_b, common_time),
        "C": resample_to_grid(df_c, common_time),
    }

    # Per-frame hierarchical selection (3-camera primary + 2-camera fallback)
    raw_rows, strict_rows, selection_log = select_best_combination(
        common_time, dfs, cams, mm_per_px
    )

    df_raw = pd.DataFrame(raw_rows)
    df_strict = pd.DataFrame(strict_rows)

    # ------- Route A (Unfiltered) — for accuracy validation in Step 8 -------
    path_unfiltered_raw = os.path.join(output_dir, "Unfiltered_Raw.csv")
    path_unfiltered_strict = os.path.join(output_dir, "Unfiltered_Strict.csv")
    df_raw.to_csv(path_unfiltered_raw, index=False)
    df_strict.to_csv(path_unfiltered_strict, index=False)

    # ------- Route B (6.0 Hz filtered) — for kinematic / reliability ------
    df_raw_b = df_raw.copy()
    df_strict_b = df_strict.copy()
    coord_cols = [c for c in df_raw_b.columns if c[:2] in ("x_", "y_", "z_")]
    for col in coord_cols:
        df_raw_b[col] = filter_data(df_raw_b[col].values, filter_cutoff_hz, restore_nan=False)
        df_strict_b[col] = filter_data(df_strict_b[col].values, filter_cutoff_hz, restore_nan=True)

    path_filtered_raw = os.path.join(output_dir, "Raw.csv")
    path_filtered_strict = os.path.join(output_dir, "Strict.csv")
    df_raw_b.to_csv(path_filtered_raw, index=False)
    df_strict_b.to_csv(path_filtered_strict, index=False)

    total_reconstructed_frames = len(df_strict)
    valid_rate_rows = []
    for lm in range(NUM_HAND_LANDMARKS):
        cols = [f"x_{lm}", f"y_{lm}", f"z_{lm}"]
        valid_mask = df_strict[cols].notna().all(axis=1)
        n_valid_lm = int(valid_mask.sum())
        valid_rate_rows.append({
            "landmark": lm,
            "valid_frames": n_valid_lm,
            "total_frames": total_reconstructed_frames,
            "valid_frame_rate_percent": (
                (n_valid_lm / total_reconstructed_frames) * 100.0
                if total_reconstructed_frames else 0.0
            ),
        })
    path_valid_frame_rate = os.path.join(output_dir, "Valid_Frame_Rate.csv")
    pd.DataFrame(valid_rate_rows).round({
        "valid_frame_rate_percent": 2
    }).to_csv(path_valid_frame_rate, index=False)

    # ------- Selection statistics -------
    counts = Counter(selection_log)
    n_salvage = sum(v for k, v in counts.items() if "*" in k)
    n_valid = sum(v for k, v in counts.items() if "*" not in k and "NaN" not in k)
    n_total = len(selection_log)
    valid_rate = (n_valid / n_total * 100.0) if n_total else 0.0

    print("\n" + "=" * 72)
    print("Selection summary")
    print("=" * 72)
    print(f"  Total frames               : {n_total}")
    print(f"  Valid (constraints passed) : {n_valid}  ({valid_rate:.1f}%)")
    print(f"  Salvaged                   : {n_salvage}")
    by_subset = {k: v for k, v in counts.items() if "*" not in k and k != "NaN"}
    if by_subset:
        print("  Selection breakdown (valid frames):")
        for sub, n in sorted(by_subset.items(), key=lambda x: -x[1]):
            print(f"    {sub:>4} : {n}")
    print("\n[done] CSVs written:")
    for p in (path_unfiltered_raw, path_unfiltered_strict,
              path_filtered_raw, path_filtered_strict,
              path_valid_frame_rate):
        print(f"  - {p}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Three-camera-primary 3D reconstruction with two-camera fallback "
            "(S1 Protocol Step 7)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--csv-a", required=True, help="Camera A 2D landmark CSV")
    p.add_argument("--csv-b", required=True, help="Camera B 2D landmark CSV")
    p.add_argument("--csv-c", required=True, help="Camera C 2D landmark CSV")
    p.add_argument("--calib", required=True, help="Stereo calibration .npz")
    p.add_argument("--sync-a", type=float, required=True,
                   help="Synchronisation offset for camera A (seconds)")
    p.add_argument("--sync-b", type=float, required=True,
                   help="Synchronisation offset for camera B (seconds)")
    p.add_argument("--sync-c", type=float, required=True,
                   help="Synchronisation offset for camera C (seconds)")
    p.add_argument("--output-dir",
                   help="Output directory (default: same as --csv-a)")
    p.add_argument("--filter-cutoff", type=float, default=DEFAULT_FILTER_CUTOFF_HZ,
                   help="Route B low-pass filter cut-off (Hz)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        run_data_integration(
            csv_a=args.csv_a, csv_b=args.csv_b, csv_c=args.csv_c,
            calib_path=args.calib,
            sync_a=args.sync_a, sync_b=args.sync_b, sync_c=args.sync_c,
            output_dir=args.output_dir,
            filter_cutoff_hz=args.filter_cutoff,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
