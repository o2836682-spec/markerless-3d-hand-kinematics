#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
single_anatomical_check.py

Single-camera (monocular) baseline of the 14-segment anatomical CV index,
for comparison against the three-camera-primary Strict reconstruction.

Description (English):
    Compute the 14-segment anatomical-length CV from a single camera CSV
    (the same 14 pairs as anatomical_check.py). The script applies
    the same 2.0 Hz Butterworth low-pass filter as the three-camera
    counterpart so that the multi-view vs. monocular comparison is fair.

    The output mean CV is the value reported in Table 1 of the manuscript
    under "Monocular Camera A/B/C" rows; the average across the three
    cameras gives "Average of three monocular views"; the lowest of the
    three (chosen post hoc per trial) gives "Best-of-three monocular".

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


DEFAULT_FILTER_CUTOFF_HZ = 2.0
DEFAULT_FPS = 30.0
MIN_VALID_SAMPLES = 20


# 14 anatomical segments (same as anatomical_check.py)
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


def filter_data(
    series: pd.Series, cutoff_hz: float, fs: float = DEFAULT_FPS, order: int = 4,
) -> pd.Series:
    """Zero-lag low-pass filter that preserves NaN positions.

    If too few valid samples are present, returns the input unchanged.
    """
    if int(series.dropna().shape[0]) < MIN_VALID_SAMPLES:
        return series

    filled = series.interpolate(method="linear", limit_direction="both")
    nyq = 0.5 * fs
    b, a = signal.butter(order, cutoff_hz / nyq, btype="low", analog=False)
    filtered = signal.filtfilt(b, a, filled)

    out = pd.Series(filtered, index=series.index)
    out[series.isna()] = np.nan
    return out


def calc_distance(df: pd.DataFrame, p1: int, p2: int) -> pd.Series:
    """Pixel-relative-scale 3D distance between two 2D landmarks (with z)."""
    dx = df[f"x_{p1}"] - df[f"x_{p2}"]
    dy = df[f"y_{p1}"] - df[f"y_{p2}"]
    dz = df[f"z_{p1}"] - df[f"z_{p2}"]
    return np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)


def run_single_anatomical_check(
    csv_single: str,
    output_path: Optional[str] = None,
    cutoff_hz: float = DEFAULT_FILTER_CUTOFF_HZ,
) -> None:
    print("=" * 72)
    print(
        f"Single-camera anatomical CV (Step 10) — {cutoff_hz:.1f} Hz Butterworth"
    )
    print("=" * 72)

    if not os.path.exists(csv_single):
        raise FileNotFoundError(f"CSV not found: {csv_single}")

    df = pd.read_csv(csv_single)
    print(f"[input] {csv_single}")

    rows = []
    for p1, p2, label in SEGMENTS:
        dist_series = calc_distance(df, p1, p2)
        dist_filtered = filter_data(dist_series, cutoff_hz)
        mean_val = float(dist_filtered.mean())
        sd_val = float(dist_filtered.std())
        cv_val = (sd_val / mean_val) * 100.0 if mean_val > 0 else np.nan
        rows.append({"Segment": label, "CV(%)": cv_val})

    res_df = pd.DataFrame(rows)
    res_df["CV(%)"] = res_df["CV(%)"].round(2)

    mean_cv = float(res_df["CV(%)"].mean(skipna=True))
    summary = pd.DataFrame([{"Segment": "Mean (14 segments)", "CV(%)": round(mean_cv, 2)}])
    out_df = pd.concat([res_df, summary], ignore_index=True)

    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(os.path.abspath(csv_single)),
            "Single_Anatomical_Report.csv",
        )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    out_df.to_csv(output_path, index=False)

    print("\n" + "=" * 72)
    print("Per-segment CV")
    print("=" * 72)
    print(out_df.to_string(index=False))
    print("=" * 72)
    print(f"[done] Report saved to: {output_path}")
    print(
        "Hint: compare this monocular mean CV with the three-camera-primary "
        "Strict CV from anatomical_check.py to quantify the gain "
        "from multi-view reconstruction."
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Single-camera 14-segment anatomical CV baseline "
            "(S1 Protocol Step 10)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--csv-single", required=True,
                   help=("Path to a single-camera _landmarks_v2.csv "
                         "produced by video_to_csv.py"))
    p.add_argument("--output",
                   help=("Output CSV path (default: <csv-single-dir>/"
                         "Single_Anatomical_Report.csv)"))
    p.add_argument("--cutoff", type=float, default=DEFAULT_FILTER_CUTOFF_HZ,
                   help="Butterworth low-pass cut-off (Hz)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        run_single_anatomical_check(
            csv_single=args.csv_single,
            output_path=args.output,
            cutoff_hz=args.cutoff,
        )
    except FileNotFoundError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
