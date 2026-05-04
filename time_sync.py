#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
time_sync.py

Temporal synchronisation of three per-camera 2D landmark timestreams
by ray-distance minimisation.

Description (English):
    Manual start of three cameras by a verbal cue introduces a residual
    temporal offset of up to several frames. For each candidate offset pair
    (ΔB, ΔC) — Camera A is treated as the time reference — we re-evaluate the
    interpolated 2D landmark positions and back-project rays from each camera
    using the calibration matrices. The offset pair adopted is the one that
    minimises the mean inter-ray distance summed over five reference landmarks
    (wrist and four MCP joints) and 100 evaluation time points.

    The output offsets are used as the --sync-a, --sync-b, and --sync-c
    arguments of data_integration.py.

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

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import minimize


TARGET_LANDMARKS = [0, 5, 9, 13, 17]   # wrist + 4 MCP joints
N_EVAL_POINTS = 100
MIN_VALID_FRAMES = 10


# --------------------------------------------------------------------------
# Camera ray geometry
# --------------------------------------------------------------------------
def get_ray(pt2d: np.ndarray, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return the camera centre C and unit ray direction V for image point pt2d
    given the 3x4 projection matrix P = K[R|t]."""
    M = P[:, :3]
    p4 = P[:, 3]
    m_inv = np.linalg.inv(M)
    C = -m_inv @ p4                        # camera centre in world coords
    uv1 = np.array([pt2d[0], pt2d[1], 1.0])
    V = m_inv @ uv1
    V = V / np.linalg.norm(V)              # unit direction
    return C, V


def dist_between_rays(
    C1: np.ndarray, V1: np.ndarray, C2: np.ndarray, V2: np.ndarray
) -> float:
    """Return the minimum Euclidean distance between two skew rays."""
    w0 = C1 - C2
    a = float(np.dot(V1, V1))
    b = float(np.dot(V1, V2))
    c = float(np.dot(V2, V2))
    d = float(np.dot(V1, w0))
    e = float(np.dot(V2, w0))

    denom = a * c - b * b
    if denom < 1e-6:
        return 0.0                         # parallel rays
    sc = (b * e - c * d) / denom
    tc = (a * e - b * d) / denom
    P1 = C1 + sc * V1
    P2 = C2 + tc * V2
    return float(np.linalg.norm(P1 - P2))


# --------------------------------------------------------------------------
# CSV loading and interpolation
# --------------------------------------------------------------------------
def normalise_time_column(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the dataframe has a 'timestamp' column; rename 'time' if needed."""
    if "timestamp" not in df.columns and "time" in df.columns:
        df = df.rename(columns={"time": "timestamp"})
    if "timestamp" not in df.columns:
        raise ValueError("CSV is missing a 'timestamp' or 'time' column.")
    return df


def get_interpolated_funcs(df: pd.DataFrame, lm_id: int) -> Optional[Dict]:
    """Build linear interpolators for x_<lm> and y_<lm> over valid frames."""
    t = df["timestamp"].values
    x = df[f"x_{lm_id}"].values
    y = df[f"y_{lm_id}"].values

    mask = ~np.isnan(x) & ~np.isnan(y)
    if int(np.sum(mask)) < MIN_VALID_FRAMES:
        return None

    fx = interp1d(t[mask], x[mask], kind="linear", fill_value="extrapolate")
    fy = interp1d(t[mask], y[mask], kind="linear", fill_value="extrapolate")
    return {
        "fx": fx, "fy": fy,
        "t_min": float(t[mask].min()),
        "t_max": float(t[mask].max()),
    }


# --------------------------------------------------------------------------
# Loss function
# --------------------------------------------------------------------------
def build_loss(
    funcs: Dict[str, Dict[int, Optional[Dict]]],
    P_A: np.ndarray,
    P_B: np.ndarray,
    P_C: Optional[np.ndarray],
    t_eval: np.ndarray,
):
    """Return a closure that computes mean inter-ray distance for given offsets."""
    def loss(params: np.ndarray) -> float:
        off_b, off_c = params
        total_error = 0.0
        count = 0
        for lm in TARGET_LANDMARKS:
            if (
                funcs["A"][lm] is None
                or funcs["B"][lm] is None
                or (P_C is not None and funcs["C"][lm] is None)
            ):
                continue

            xs_a = funcs["A"][lm]["fx"](t_eval)
            ys_a = funcs["A"][lm]["fy"](t_eval)

            # Camera B's frame at world time t corresponds to its own time (t + offset_B)
            xs_b = funcs["B"][lm]["fx"](t_eval + off_b)
            ys_b = funcs["B"][lm]["fy"](t_eval + off_b)

            if P_C is not None:
                xs_c = funcs["C"][lm]["fx"](t_eval + off_c)
                ys_c = funcs["C"][lm]["fy"](t_eval + off_c)

            for i in range(len(t_eval)):
                C_a, V_a = get_ray(np.array([xs_a[i], ys_a[i]]), P_A)
                C_b, V_b = get_ray(np.array([xs_b[i], ys_b[i]]), P_B)
                total_error += dist_between_rays(C_a, V_a, C_b, V_b)
                count += 1
                if P_C is not None:
                    C_c, V_c = get_ray(np.array([xs_c[i], ys_c[i]]), P_C)
                    total_error += dist_between_rays(C_a, V_a, C_c, V_c)
                    total_error += dist_between_rays(C_b, V_b, C_c, V_c)
                    count += 2

        return total_error / count if count > 0 else 1e9
    return loss


# --------------------------------------------------------------------------
# Main entry
# --------------------------------------------------------------------------
def run_time_sync(
    csv_a: str, csv_b: str, csv_c: str, calib_path: str,
) -> Tuple[float, float, float]:
    """Return (sync_a, sync_b, sync_c)."""
    print("=" * 72)
    print("Temporal synchronisation by ray-distance minimisation")
    print("=" * 72)

    if not os.path.exists(calib_path):
        raise FileNotFoundError(f"Calibration file not found: {calib_path}")
    calib = np.load(calib_path)

    df_a = normalise_time_column(pd.read_csv(csv_a))
    df_b = normalise_time_column(pd.read_csv(csv_b))
    df_c = normalise_time_column(pd.read_csv(csv_c))

    # Build projection matrices: A is reference (R=I, T=0)
    K_A = calib["mtx_A"]
    P_A = K_A @ np.hstack((np.eye(3), np.zeros((3, 1))))
    K_B = calib["mtx_B"]
    P_B = K_B @ np.hstack((calib["R_AB"], calib["T_AB"]))

    P_C: Optional[np.ndarray]
    if "R_AC" in calib.files:
        K_C = calib["mtx_C"]
        P_C = K_C @ np.hstack((calib["R_AC"], calib["T_AC"]))
    else:
        print("[warning] R_AC not present in calibration; using A-B only")
        P_C = None

    # Build interpolators per camera per landmark
    print("[interpolators] Building per-landmark linear interpolators ...")
    funcs: Dict[str, Dict[int, Optional[Dict]]] = {"A": {}, "B": {}, "C": {}}
    for lm in TARGET_LANDMARKS:
        funcs["A"][lm] = get_interpolated_funcs(df_a, lm)
        funcs["B"][lm] = get_interpolated_funcs(df_b, lm)
        funcs["C"][lm] = get_interpolated_funcs(df_c, lm)

    t_start = max(
        df_a["timestamp"].min(),
        df_b["timestamp"].min(),
        df_c["timestamp"].min(),
    ) + 1.0
    t_end = min(
        df_a["timestamp"].max(),
        df_b["timestamp"].max(),
        df_c["timestamp"].max(),
    ) - 1.0
    if t_end <= t_start:
        raise RuntimeError(
            "No overlapping time interval across the three cameras. "
            "Check that the three videos cover the same task period."
        )

    t_eval = np.linspace(t_start, t_end, N_EVAL_POINTS)

    print("[optimise] Running Nelder-Mead optimisation over (Δ_B, Δ_C) ...")
    loss = build_loss(funcs, P_A, P_B, P_C, t_eval)
    res = minimize(loss, x0=[0.0, 0.0], method="Nelder-Mead", tol=1e-4)

    sync_a = 0.0
    sync_b = float(res.x[0])
    sync_c = float(res.x[1]) if P_C is not None else 0.0
    score = float(res.fun)

    print("\n" + "=" * 72)
    print("Synchronisation result")
    print("=" * 72)
    print(f"  SYNC_TIME_A: {sync_a:.5f}    (reference)")
    print(f"  SYNC_TIME_B: {sync_b:.5f}")
    print(f"  SYNC_TIME_C: {sync_c:.5f}")
    print(f"  Mean inter-ray distance score: {score:.4f}")
    print("=" * 72)
    print(
        "Use the three SYNC_TIME values as the --sync-a, --sync-b, and "
        "--sync-c arguments of data_integration.py."
    )
    return sync_a, sync_b, sync_c


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Temporal synchronisation of three per-camera 2D landmark CSVs "
            "by ray-distance minimisation (S1 Protocol Step 6)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--csv-a", required=True, help="Camera A 2D landmark CSV")
    p.add_argument("--csv-b", required=True, help="Camera B 2D landmark CSV")
    p.add_argument("--csv-c", required=True, help="Camera C 2D landmark CSV")
    p.add_argument(
        "--calib", required=True,
        help="Stereo calibration .npz from calibration.py",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        run_time_sync(
            csv_a=args.csv_a,
            csv_b=args.csv_b,
            csv_c=args.csv_c,
            calib_path=args.calib,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
