#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
database.py

Database construction for the test–retest reliability analysis
(14 anatomical segments × 2 trials per participant per condition).

Description (English):
    For one (subject, condition) pair, compute the trial-wise mean of each of
    the 14 anatomical segment lengths from two Strict.csv files (Trial 1 and
    Trial 2) and append 14 rows to a long-format reliability database. When
    the (SubjectID, Condition) pair already exists in the database, the old
    rows are replaced (overwrite-and-append semantics).

    Condition-label normalisation: by default, the --condition argument is
    converted to a canonical form (whitespace stripped, ASCII underscores,
    title-case for each underscore-delimited token). This addresses an
    operational issue identified in pre-publication data review where
    case-sensitive duplicates (e.g. "Paretic_Bottle" and "PARETIC_Bottle")
    were inadvertently introduced and propagated to the ICC step.

Reference:
    [Author et al.] (2026). Three-view synchronized smartphone workflow for
    markerless 3D reconstruction of reach-and-grasp kinematics in post-stroke
    hemiparesis. PLOS ONE.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


# 14 anatomical segments — must match anatomical_check.py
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

# Canonical condition labels recommended for this protocol
CANONICAL_CONDITIONS = ("Paretic_Bottle", "Non_Bottle", "Paretic_Ball", "Non_Ball")


# --------------------------------------------------------------------------
# Condition-label normalisation
# --------------------------------------------------------------------------
def normalise_condition_label(label: str) -> str:
    """Return a canonicalised condition label.

    Steps:
        1. Strip leading/trailing whitespace.
        2. Replace hyphens, en-dashes, and runs of whitespace with underscores.
        3. Title-case each underscore-delimited token (preserving acronyms ALLCAPS
           if the token is fully uppercase already).
    Examples:
        "PARETIC_Bottle"   -> "Paretic_Bottle"
        " paretic-bottle " -> "Paretic_Bottle"
        "Non bottle"       -> "Non_Bottle"
    """
    s = label.strip()
    s = re.sub(r"[\s\-\u2013\u2014]+", "_", s)        # whitespace and dashes -> underscore
    s = re.sub(r"_+", "_", s)                          # collapse repeated underscores
    s = s.strip("_")
    parts = [p.title() for p in s.split("_")]
    return "_".join(parts)


def warn_about_case_collisions(db: pd.DataFrame, target_condition: str) -> None:
    """Emit a warning if the existing DB contains conditions that differ from
    target_condition only in case / punctuation / whitespace."""
    if "Condition" not in db.columns:
        return
    existing = db["Condition"].dropna().unique().tolist()
    target_canon = normalise_condition_label(target_condition)
    collisions = [
        c for c in existing
        if c != target_condition and normalise_condition_label(c) == target_canon
    ]
    if collisions:
        print(
            "[warning] Case/punctuation collision detected in the existing "
            f"database. Conditions {collisions} normalise to "
            f"'{target_canon}', the same as the new entry. The new entry "
            "will replace ALL matching rows (under the new canonical label). "
            "If this is unintended, re-run with --no-normalize-condition.",
            file=sys.stderr,
        )


# --------------------------------------------------------------------------
# Segment-length computation
# --------------------------------------------------------------------------
def calc_segment_mean(df: pd.DataFrame, p1: int, p2: int) -> float:
    """Mean Euclidean distance (mm) between landmarks p1 and p2 over all frames.

    NaN values (rescue frames in the Strict route) are excluded by np.nanmean.
    """
    dist = np.sqrt(
        (df[f"x_{p1}"] - df[f"x_{p2}"]) ** 2
        + (df[f"y_{p1}"] - df[f"y_{p2}"]) ** 2
        + (df[f"z_{p1}"] - df[f"z_{p2}"]) ** 2
    )
    return float(np.nanmean(dist.values))


# --------------------------------------------------------------------------
# Database append / replace
# --------------------------------------------------------------------------
def append_or_replace(
    db_path: str, new_rows: pd.DataFrame, subject_id: str, condition: str,
) -> pd.DataFrame:
    """Append new_rows to the database. If an entry with the same
    (SubjectID, Condition) already exists, drop those rows first."""
    if os.path.exists(db_path):
        try:
            db = pd.read_csv(db_path, encoding="utf-8-sig")
        except pd.errors.EmptyDataError:
            db = pd.DataFrame(columns=new_rows.columns)
    else:
        db = pd.DataFrame(columns=new_rows.columns)

    is_exist = (db.get("SubjectID") == subject_id) & (db.get("Condition") == condition)
    if hasattr(is_exist, "any") and bool(is_exist.any()):
        n_replaced = int(is_exist.sum())
        print(
            f"[info] Replacing {n_replaced} existing rows for "
            f"({subject_id}, {condition})"
        )
        db = db[~is_exist]
    return pd.concat([db, new_rows], ignore_index=True)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def run_database_build(
    subject_id: str,
    condition: str,
    trial1_path: str,
    trial2_path: str,
    db_path: str,
    normalize_condition: bool = True,
) -> None:
    print("=" * 72)
    print("Database construction for ICC analysis (S1 Protocol Step 11)")
    print("=" * 72)

    if not os.path.exists(trial1_path):
        raise FileNotFoundError(f"Trial 1 CSV not found: {trial1_path}")
    if not os.path.exists(trial2_path):
        raise FileNotFoundError(f"Trial 2 CSV not found: {trial2_path}")

    # Normalise the condition label (default behaviour)
    raw_condition = condition
    if normalize_condition:
        condition = normalise_condition_label(raw_condition)
        if condition != raw_condition:
            print(
                f"[normalize] Condition label '{raw_condition}' "
                f"-> '{condition}' (canonical form)"
            )
        if condition not in CANONICAL_CONDITIONS:
            print(
                f"[notice] '{condition}' is not one of the recommended "
                f"canonical labels {CANONICAL_CONDITIONS}; "
                "this is allowed but will not align with Table 2 unless "
                "you also adjust the manuscript."
            )

    # Pre-flight collision check against the existing DB
    if os.path.exists(db_path):
        try:
            existing = pd.read_csv(db_path, encoding="utf-8-sig")
            warn_about_case_collisions(existing, condition)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            pass

    print(f"[input] Subject  : {subject_id}")
    print(f"[input] Condition: {condition}")
    print(f"[input] Trial 1  : {trial1_path}")
    print(f"[input] Trial 2  : {trial2_path}")

    df1 = pd.read_csv(trial1_path)
    df2 = pd.read_csv(trial2_path)

    rows = []
    for p1, p2, label in SEGMENTS:
        m1 = calc_segment_mean(df1, p1, p2)
        m2 = calc_segment_mean(df2, p1, p2)
        rows.append({
            "SubjectID": subject_id,
            "Condition": condition,
            "Segment": label,
            "Set1_Mean": m1,
            "Set2_Mean": m2,
        })

    new_df = pd.DataFrame(rows)
    new_df[["Set1_Mean", "Set2_Mean"]] = new_df[["Set1_Mean", "Set2_Mean"]].round(3)

    db = append_or_replace(db_path, new_df, subject_id, condition)

    os.makedirs(os.path.dirname(os.path.abspath(db_path)) or ".", exist_ok=True)
    db.to_csv(db_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print(f"[done] Database updated: {db_path}")
    print(f"  Rows added/replaced for ({subject_id}, {condition}): "
          f"{len(new_df)} segments")
    print(f"  Total rows in database: {len(db)}")
    print("=" * 72)
    print(new_df[["Segment", "Set1_Mean", "Set2_Mean"]].to_string(index=False))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Append per-trial 14-segment mean lengths to the reliability "
            "database (S1 Protocol Step 11)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--subject-id", required=True,
                   help="Participant identifier (e.g. L05)")
    p.add_argument("--condition", required=True,
                   help=("Condition label. Recommended canonical labels: "
                         f"{', '.join(CANONICAL_CONDITIONS)}"))
    p.add_argument("--trial1", required=True,
                   help="Path to Trial 1 Strict.csv (6.0 Hz filtered, Step 7)")
    p.add_argument("--trial2", required=True,
                   help="Path to Trial 2 Strict.csv (6.0 Hz filtered, Step 7)")
    p.add_argument("--db-path", required=True,
                   help="Reliability database CSV (will be created if missing)")
    p.add_argument(
        "--no-normalize-condition", dest="normalize_condition",
        action="store_false",
        help=("Disable condition-label normalisation. NOT recommended for "
              "publication-grade data; the default behaviour fixes the "
              "case-sensitive duplicate problem identified in the data review."),
    )
    p.set_defaults(normalize_condition=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        run_database_build(
            subject_id=args.subject_id,
            condition=args.condition,
            trial1_path=args.trial1,
            trial2_path=args.trial2,
            db_path=args.db_path,
            normalize_condition=args.normalize_condition,
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
