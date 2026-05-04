#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
icc.py

Test–retest reliability (ICC), standard error of measurement (SEM),
and minimal detectable change at the 95 % confidence level (MDC95)
for each of the 14 anatomical segments × condition combinations.

Description (English):
    Compute ICC(2,1), 95% confidence interval (returned by pingouin), SEM, and
    MDC95 for each (Condition × Segment) cell in the reliability database
    constructed by database.py. ICC(2,1) is the two-way random-
    effects, absolute-agreement, single-measurement intraclass correlation
    coefficient (Koo & Li 2016).

    SEM is computed as SD × √(1 - ICC) where SD is the pooled standard
    deviation across both sessions; MDC95 is 1.96 × √2 × SEM.

    The script normalises condition labels by default (matching the
    normalisation rule in Step 11) so that case-sensitive duplicates in the
    database collapse to a single record. Disable with
    --no-normalize-condition if you need to preserve raw labels.

Reference:
    Koo TK, Li MY. A guideline of selecting and reporting intraclass
    correlation coefficients for reliability research. J Chiropr Med.
    2016;15(2):155–163.

    [Author et al.] (2026). Three-view synchronized smartphone workflow for
    markerless 3D reconstruction of reach-and-grasp kinematics in post-stroke
    hemiparesis. PLOS ONE.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from typing import List, Optional

import numpy as np
import pandas as pd


MIN_SUBJECTS_FOR_ICC = 2

# Canonical 14-segment order for the output (matches the manuscript Table 2)
SEGMENT_ORDER = [
    "Thumb Proximal",
    "Thumb Distal",
    "Index Proximal",
    "Index Intermediate",
    "Index Distal",
    "Middle Proximal",
    "Middle Distal",
    "Pinky Proximal",
    "Pinky Distal",
    "Width Index-Mid",
    "Width Mid-Ring",
    "Width Ring-Pinky",
    "Wrist-Index",
    "Wrist-Pinky",
]


# --------------------------------------------------------------------------
# Condition-label normalisation (must match database.py)
# --------------------------------------------------------------------------
def normalise_condition_label(label: str) -> str:
    """Title-case canonicalisation, identical to database.py."""
    if not isinstance(label, str):
        return label
    s = label.strip()
    s = re.sub(r"[\s\-\u2013\u2014]+", "_", s)
    s = re.sub(r"_+", "_", s)
    s = s.strip("_")
    parts = [p.title() for p in s.split("_")]
    return "_".join(parts)


def report_collisions(df: pd.DataFrame) -> None:
    """If multiple raw condition labels normalise to the same canonical form,
    print a notice listing the collapsed groups."""
    raw = df["Condition"].dropna().unique().tolist()
    by_canon: dict[str, list[str]] = {}
    for r in raw:
        c = normalise_condition_label(r)
        by_canon.setdefault(c, []).append(r)
    collapsed = {c: rs for c, rs in by_canon.items() if len(rs) > 1}
    if collapsed:
        print("[normalize] Condition-label collisions collapsed by normalisation:")
        for canon, rs in collapsed.items():
            print(f"  {rs}  ->  '{canon}'")


# --------------------------------------------------------------------------
# Reliability statistics
# --------------------------------------------------------------------------
def manual_icc_2_1(cell_data: pd.DataFrame):
    """Manual ICC(2,1) implementation — two-way random-effects, absolute-agreement,
    single-measurement intraclass correlation coefficient.

    Used as a fallback when pingouin refuses to compute (e.g. fewer than 5
    total measurements, which excludes typical 2-subject × 2-session pilot data).

    Implementation follows McGraw & Wong (1996) and Koo & Li (2016):
        ICC(2,1) = (MS_R - MS_E) /
                   (MS_R + (k-1) * MS_E + k * (MS_C - MS_E) / n)
    where n = number of subjects, k = number of sessions, and MS_R, MS_C, MS_E
    are the mean squares of subjects, sessions, and residual error from the
    two-way ANOVA, respectively.

    Returns (icc, n_subjects). 95% CI is not computed in the manual fallback.
    """
    pivot = cell_data.pivot_table(
        index="SubjectID", columns="Session", values="Measurement", aggfunc="first"
    ).dropna()
    n_subjects = int(pivot.shape[0])
    n_sessions = int(pivot.shape[1])

    if n_subjects < 2 or n_sessions < 2:
        return np.nan, n_subjects

    M = pivot.values.astype(float)
    n, k = M.shape
    grand_mean = float(M.mean())
    row_means = M.mean(axis=1)
    col_means = M.mean(axis=0)

    # Sum of squares (two-way ANOVA without interaction term)
    SS_R = float(k * np.sum((row_means - grand_mean) ** 2))
    SS_C = float(n * np.sum((col_means - grand_mean) ** 2))
    SS_T = float(np.sum((M - grand_mean) ** 2))
    SS_E = SS_T - SS_R - SS_C

    df_R = n - 1
    df_C = k - 1
    df_E = (n - 1) * (k - 1)

    if df_R == 0 or df_E == 0:
        return np.nan, n_subjects

    MS_R = SS_R / df_R
    MS_C = SS_C / df_C
    MS_E = SS_E / df_E

    denom = MS_R + (k - 1) * MS_E + k * (MS_C - MS_E) / n
    if denom <= 0:
        return np.nan, n_subjects
    icc = (MS_R - MS_E) / denom
    return float(icc), n_subjects


def compute_per_cell_reliability(cell_data: pd.DataFrame):
    """For a (condition, segment) subset of the long-format DB, return
    (icc, ci_lower, ci_upper, sem, mdc95, n_subjects, source).

    Tries pingouin first; if pingouin refuses (e.g. too few total samples),
    falls back to a manual ICC(2,1) computation. The ``source`` value records
    which path produced the estimate ("pingouin" or "manual").
    """
    n_subjects = int(cell_data["SubjectID"].nunique())
    if n_subjects < MIN_SUBJECTS_FOR_ICC:
        return np.nan, np.nan, np.nan, np.nan, np.nan, n_subjects, "skipped"

    icc_21: float
    ci_lower: float = np.nan
    ci_upper: float = np.nan
    source = "pingouin"

    # ---- Primary path: pingouin (returns 95% CI when it succeeds) ----
    try:
        import pingouin as pg
        icc_result = pg.intraclass_corr(
            data=cell_data,
            targets="SubjectID",
            raters="Session",
            ratings="Measurement",
        )
        icc_row = icc_result.loc[icc_result["Type"] == "ICC2"]
        if icc_row.empty:
            raise RuntimeError("pingouin did not return an ICC2 row")
        icc_21 = float(icc_row["ICC"].values[0])
        ci_lo, ci_hi = icc_row["CI95%"].values[0]
        ci_lower = float(ci_lo)
        ci_upper = float(ci_hi)
    except Exception:
        # ---- Fallback: manual ICC(2,1), no CI ----
        icc_21, _ = manual_icc_2_1(cell_data)
        source = "manual"

    if np.isnan(icc_21):
        return np.nan, np.nan, np.nan, np.nan, np.nan, n_subjects, source

    measurements = cell_data["Measurement"].dropna().values
    if measurements.size <= 1:
        return icc_21, ci_lower, ci_upper, np.nan, np.nan, n_subjects, source

    total_sd = float(np.std(measurements, ddof=1))
    # SEM = SD * sqrt(1 - ICC); guard against negative ICC values
    # (which can occur when between-subject variance is small)
    sem = total_sd * float(np.sqrt(max(1.0 - icc_21, 0.0)))
    mdc95 = 1.96 * float(np.sqrt(2.0)) * sem

    return icc_21, ci_lower, ci_upper, sem, mdc95, n_subjects, source


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def run_icc(
    db_path: str,
    output_path: str,
    normalize_condition: bool = True,
    pool_conditions: bool = False,
    on_duplicates: str = "first",
) -> None:
    print("=" * 72)
    print("Reliability analysis: ICC(2,1), SEM, MDC95 (S1 Protocol Step 12)")
    print("=" * 72)

    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f"Reliability database not found: {db_path}\n"
            "Run database.py first."
        )

    df = pd.read_csv(db_path, encoding="utf-8-sig")

    required_cols = {"SubjectID", "Condition", "Segment", "Set1_Mean", "Set2_Mean"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"Database is missing required columns: {missing}. "
            "Re-build the database with database.py."
        )

    print(f"[input] Database     : {db_path}")
    print(f"[input] Rows         : {len(df)}")
    print(f"[input] Subjects     : {df['SubjectID'].nunique()}")
    print(f"[input] Raw conditions: {sorted(df['Condition'].dropna().unique().tolist())}")

    if normalize_condition:
        report_collisions(df)
        df["Condition"] = df["Condition"].apply(normalise_condition_label)
        print(
            "[normalize] After normalisation, conditions: "
            f"{sorted(df['Condition'].dropna().unique().tolist())}"
        )

    # ----------------------------------------------------------------------
    # Duplicate handling after normalisation.
    # Case-sensitive duplicates (e.g. "Paretic_Bottle" + "PARETIC_Bottle"
    # collapsing to "Paretic_Bottle") leave duplicate rows for the same
    # (SubjectID, Condition, Segment). The manuscript Table 2 was
    # generated by manually excluding the uppercase rows. The cleanest
    # publication-grade default is to detect duplicates, print a clear
    # warning, and collapse by --on-duplicates strategy (mean by default).
    # ----------------------------------------------------------------------
    dup_mask = df.duplicated(subset=["SubjectID", "Condition", "Segment"], keep=False)
    if dup_mask.any():
        n_dup_rows = int(dup_mask.sum())
        groups = (
            df[dup_mask]
            .groupby(["SubjectID", "Condition", "Segment"])
            .size()
            .reset_index(name="n_rows")
        )
        print(
            f"[duplicates] {n_dup_rows} rows belong to "
            f"{len(groups)} (SubjectID, Condition, Segment) groups with "
            f"more than one entry. Strategy: '{on_duplicates}'."
        )
        if on_duplicates == "error":
            raise ValueError(
                "Duplicate (SubjectID, Condition, Segment) entries detected "
                "after normalisation. Resolve manually, or re-run with "
                "--on-duplicates {mean,first,last}."
            )
        if on_duplicates == "mean":
            df = (
                df.groupby(["SubjectID", "Condition", "Segment"], as_index=False)
                  .agg({"Set1_Mean": "mean", "Set2_Mean": "mean"})
            )
        elif on_duplicates == "first":
            df = df.drop_duplicates(
                subset=["SubjectID", "Condition", "Segment"], keep="first"
            )
        elif on_duplicates == "last":
            df = df.drop_duplicates(
                subset=["SubjectID", "Condition", "Segment"], keep="last"
            )
        else:
            raise ValueError(f"Unknown --on-duplicates value: {on_duplicates}")
        print(
            f"[duplicates] Collapsed; "
            f"{len(df)} rows remaining after applying '{on_duplicates}'."
        )

    if pool_conditions:
        # For pooled analysis we treat each (subject, condition) pair as one
        # "subject" for ICC purposes. This reproduces Table 2 of the manuscript.
        print(
            "[pool] --pool-conditions enabled: each (SubjectID, Condition) is "
            "treated as one ICC unit. Output uses 'All_Conditions' as the "
            "Condition label."
        )
        df = df.copy()
        df["SubjectID"] = df["SubjectID"].astype(str) + "_" + df["Condition"].astype(str)
        df["Condition"] = "All_Conditions"

    # Long format for pingouin
    df_long = pd.melt(
        df,
        id_vars=["SubjectID", "Condition", "Segment"],
        value_vars=["Set1_Mean", "Set2_Mean"],
        var_name="Session",
        value_name="Measurement",
    )

    conditions = sorted(df["Condition"].dropna().unique().tolist())
    final_results = []

    for condition in conditions:
        print(f"\n[ICC] Computing reliability for condition: {condition}")
        for segment in SEGMENT_ORDER:
            cell = df_long[
                (df_long["Condition"] == condition)
                & (df_long["Segment"] == segment)
            ].dropna(subset=["Measurement"])

            icc, ci_lo, ci_hi, sem, mdc95, n, source = compute_per_cell_reliability(cell)
            if n < MIN_SUBJECTS_FOR_ICC:
                # Skipping but record nothing — informative for the user
                print(
                    f"  [skip] {segment:<22}  n={n}  "
                    "(< 2 subjects; ICC undefined for this cell)"
                )
                continue

            final_results.append({
                "Condition": condition,
                "Segment": segment,
                "N": n,
                "ICC(2,1)": icc,
                "95% CI": (
                    f"[{ci_lo:.2f}, {ci_hi:.2f}]" if not np.isnan(ci_lo) else ""
                ),
                "SEM (mm)": sem,
                "MDC95 (mm)": mdc95,
                "Source": source,
            })

    res_df = pd.DataFrame(final_results)
    if not res_df.empty:
        res_df = res_df.round({"ICC(2,1)": 3, "SEM (mm)": 2, "MDC95 (mm)": 2})

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    res_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print(f"[done] Reliability table saved to: {output_path}")
    print("=" * 72)
    if not res_df.empty:
        print(res_df.to_string(index=False))
        # Per-condition summary
        print("-" * 72)
        for cond in res_df["Condition"].unique():
            sub = res_df[res_df["Condition"] == cond]
            mean_icc = float(sub["ICC(2,1)"].mean(skipna=True))
            mean_sem = float(sub["SEM (mm)"].mean(skipna=True))
            mean_mdc = float(sub["MDC95 (mm)"].mean(skipna=True))
            print(
                f"  {cond:<20}  "
                f"mean ICC={mean_icc:.3f}  "
                f"mean SEM={mean_sem:.2f} mm  "
                f"mean MDC95={mean_mdc:.2f} mm"
            )
    else:
        print("[warning] No reliable cells produced "
              "(every (condition, segment) had < 2 subjects).")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Compute ICC(2,1), SEM, and MDC95 from the reliability database "
            "(S1 Protocol Step 12)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--db-path", required=True,
                   help="Reliability database CSV from database.py")
    p.add_argument("--output", required=True,
                   help="Output CSV with per-cell ICC, SEM, MDC95")
    p.add_argument(
        "--no-normalize-condition", dest="normalize_condition",
        action="store_false",
        help=("Disable condition-label normalisation. NOT recommended; "
              "the default fixes case-sensitive duplicates in the database."),
    )
    p.add_argument(
        "--pool-conditions", action="store_true",
        help=("Pool conditions for ICC: treat each (SubjectID, Condition) "
              "pair as one ICC unit. Reproduces the manuscript Table 2 "
              "(2 participants × 2 conditions = 4 paired observations per "
              "segment)."),
    )
    p.add_argument(
        "--on-duplicates", choices=["mean", "first", "last", "error"],
        default="first",
        help=("Strategy for resolving duplicate (SubjectID, Condition, "
              "Segment) rows after condition-label normalisation. "
              "'first' (default): keep the first occurrence in the file "
              "(matches the manuscript Table 2 — manual exclusion of "
              "later-appearing uppercase PARETIC_Bottle rows). "
              "'last': keep the last. "
              "'mean': average the duplicates. "
              "'error': abort and require manual cleanup."),
    )
    p.set_defaults(normalize_condition=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        run_icc(
            db_path=args.db_path,
            output_path=args.output,
            normalize_condition=args.normalize_condition,
            pool_conditions=args.pool_conditions,
            on_duplicates=args.on_duplicates,
        )
    except (FileNotFoundError, ValueError, ImportError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
