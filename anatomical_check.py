#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
anatomical_check.py

14-segment anatomical-length consistency on the Route-A Unfiltered dataset
(Raw and Strict), with a 2.0 Hz Butterworth low-pass filter.

Description (English):
    For each of 14 pre-specified anatomical segments (proximal and distal
    phalanx lengths and inter-finger widths), compute the per-frame Euclidean
    distance between the two contributing 3D landmarks on the 2.0 Hz–filtered
    Unfiltered dataset (Route A). Report mean, SD, and coefficient of
    variation (CV = SD/mean) per segment, separately for Raw (rescue-frame
    retained) and Strict (rescue-frame excluded) routes.

Reference:
    [Author et al.] (2026). Three-view synchronized smartphone workflow for
    markerless 3D reconstruction of reach-and-grasp kinematics in post-stroke
    hemiparesis. PLOS ONE.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal


DEFAULT_FILTER_CUTOFF_HZ = 2.0     # anatomical-stability filter (single application)
DEFAULT_FPS = 30.0


# 14 anatomical segments — match the 14 rows of Table 2 in the manuscript
SEGMENTS: List[Tuple[int, int, str]] = [
    (1, 2,  "Thumb Proximal"),
    (2, 3,  "Thumb Distal"),
    (5, 6,  "Index Proximal"),
    (6, 7,  "Index Intermediate"),
    (7, 8,  "Index Distal"),
    (9, 10, "Middle Proximal"),
    (11, 12, "Middle Distal"),
    (17, 18, "Pinky Proximal"),
    (19, 20, "Pinky Distal"),
    (5, 9,  "Width Index-Mid"),
    (9, 13, "Width Mid-Ring"),
    (13, 17, "Width Ring-Pinky"),
    (0, 5,  "Wrist-Index"),
    (0, 17, "Wrist-Pinky"),
]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def filter_data(
    data: np.ndarray, cutoff_hz: float, fs: float = DEFAULT_FPS,
    restore_nan: bool = False,
) -> np.ndarray:
    """4th-order zero-lag Butterworth low-pass; preserves NaN for Strict route."""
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


def calculate_distance(df: pd.DataFrame, p1: int, p2: int) -> pd.Series:
    """Euclidean distance between two 3D landmarks on each frame."""
    return np.sqrt(
        (df[f"x_{p1}"] - df[f"x_{p2}"]) ** 2
        + (df[f"y_{p1}"] - df[f"y_{p2}"]) ** 2
        + (df[f"z_{p1}"] - df[f"z_{p2}"]) ** 2
    )


def analyze_segment(
    df: pd.DataFrame, p1: int, p2: int, cutoff_hz: float, is_strict: bool
) -> Tuple[float, float, float]:
    dist = calculate_distance(df, p1, p2).values.astype(float)
    dist_filtered = filter_data(dist, cutoff_hz, restore_nan=is_strict)
    mean_len = float(np.nanmean(dist_filtered))
    std_len = float(np.nanstd(dist_filtered))
    cv = (std_len / mean_len) * 100.0 if mean_len and not np.isnan(mean_len) else np.nan
    return mean_len, std_len, cv


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def run_anatomical_check(
    csv_raw: str,
    csv_strict: Optional[str] = None,
    output_path: Optional[str] = None,
    cutoff_hz: float = DEFAULT_FILTER_CUTOFF_HZ,
) -> None:
    print("=" * 72)
    print(f"Anatomical-length consistency (Step 9) — {cutoff_hz:.1f} Hz Butterworth")
    print("=" * 72)

    if csv_strict is None:
        csv_strict = csv_raw.replace("_Raw.csv", "_Strict.csv")
    if not os.path.exists(csv_raw):
        raise FileNotFoundError(f"Raw CSV not found: {csv_raw}")
    if not os.path.exists(csv_strict):
        raise FileNotFoundError(f"Strict CSV not found: {csv_strict}")

    df_raw = pd.read_csv(csv_raw)
    df_strict = pd.read_csv(csv_strict)
    print(f"[input] Raw    : {csv_raw}")
    print(f"[input] Strict : {csv_strict}")

    rows = []
    for p1, p2, label in SEGMENTS:
        r_mean, r_sd, r_cv = analyze_segment(df_raw,    p1, p2, cutoff_hz, is_strict=False)
        s_mean, s_sd, s_cv = analyze_segment(df_strict, p1, p2, cutoff_hz, is_strict=True)
        rows.append({
            "Segment": label,
            "Pair": f"{p1}-{p2}",
            "Raw_Mean": r_mean, "Raw_SD": r_sd, "Raw_CV": r_cv,
            "Strict_Mean": s_mean, "Strict_SD": s_sd, "Strict_CV": s_cv,
            "CV_Diff": (r_cv - s_cv) if (
                not np.isnan(r_cv) and not np.isnan(s_cv)
            ) else np.nan,
        })

    df_res = pd.DataFrame(rows)
    round_cols = ["Raw_Mean", "Raw_SD", "Raw_CV",
                  "Strict_Mean", "Strict_SD", "Strict_CV", "CV_Diff"]
    df_res[round_cols] = df_res[round_cols].round(2)

    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(os.path.abspath(csv_raw)),
            "Anatomical_Comparison_Report.csv",
        )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    df_res.to_csv(output_path, index=False)

    print("\n" + "=" * 72)
    print(f"[done] Report saved to: {output_path}")
    print("=" * 72)
    print(df_res[["Segment", "Raw_CV", "Strict_CV", "CV_Diff"]].to_string(index=False))
    mean_strict_cv = df_res["Strict_CV"].mean(skipna=True)
    print("-" * 72)
    print(f"  Mean of 14-segment Strict CV : {mean_strict_cv:.2f} %")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "14-segment anatomical-length consistency on the Route-A "
            "Unfiltered dataset (S1 Protocol Step 9). "
            "Applies a 2.0 Hz Butterworth low-pass once."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--csv-raw", required=True,
                   help="Path to Unfiltered_Raw.csv from Step 7")
    p.add_argument("--csv-strict",
                   help=("Path to Unfiltered_Strict.csv (default: derived "
                         "from --csv-raw by substituting _Raw.csv -> _Strict.csv)"))
    p.add_argument("--output",
                   help=("Output CSV path (default: <csv-raw-dir>/"
                         "Anatomical_Comparison_Report.csv)"))
    p.add_argument("--cutoff", type=float, default=DEFAULT_FILTER_CUTOFF_HZ,
                   help="Butterworth low-pass cut-off (Hz)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        run_anatomical_check(
            csv_raw=args.csv_raw,
            csv_strict=args.csv_strict,
            output_path=args.output,
            cutoff_hz=args.cutoff,
        )
    except FileNotFoundError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
