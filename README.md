# Markerless 3D hand kinematics — analysis pipeline

This directory contains the Python scripts that implement the analysis
pipeline described in:

> [Author et al.] (2026). *Three-view synchronized smartphone workflow for
> markerless 3D reconstruction of reach-and-grasp kinematics in post-stroke
> hemiparesis*. **PLOS ONE** (Lab Protocol).
> Protocol DOI: `dx.doi.org/10.17504/protocols.io.[to be assigned]`.

The scripts are designed to be run sequentially. They correspond to the
twelve numbered steps of S1 Protocol; the Steps 1, 3, 4 are operator
procedures (camera setup, participant preparation, recording) with no
software. Steps 11–12 are implemented by database.py and icc.py.

The scripts here cover the protocol steps that produce 3D coordinates,
validation tables, and reliability outputs.

## File-to-step mapping

| Step | Script                                                  | Purpose                                                    |
|-----:|---------------------------------------------------------|------------------------------------------------------------|
|   2  | `calibration.py`                        | Three-camera stereo calibration from checkerboard videos   |
|   5  | `video_to_csv.py`                          | Per-camera 2D hand-landmark extraction (MediaPipe Hands)   |
|   6  | `time_sync.py`                                | Temporal sync by ray-distance minimisation                 |
|   7  | `data_integration.py`       | 3D reconstruction (3-camera primary, 2-camera fallback)    |
|   8  | `reprojection.py`                         | Reprojection-error validation + ±30 % sensitivity          |
|   9  | `anatomical_check.py`                         | 14-segment anatomical-length consistency (Strict CV)       |
|  10  | `single_anatomical_check.py`                  | Single-camera (monocular) baseline of 14-segment CV        |
|  11  | `database.py`                                 | Append per-trial 14-segment means to the reliability DB    |
|  12  | `icc.py`                                      | ICC(2,1), 95 % CI, SEM, MDC95 from the reliability DB      |

## Installation

```bash
# 1. Create a virtual environment (Python 3.11.x)
python -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

You also need to download the MediaPipe Hand Landmarker model:

```bash
curl -L -o hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

## Recommended directory layout

The scripts read inputs and write outputs to wherever the CLI flags point;
they no longer assume any particular directory layout. The layout below is
**only a recommendation** that pairs cleanly with S1 Protocol's file-naming
convention.

```
project/
├── L01/                          # one folder per participant
│   ├── calibration/
│   │   ├── camera_a.MOV
│   │   ├── camera_b.MOV
│   │   ├── camera_c.MOV
│   │   └── stereo_camera_data_synced.npz   # produced by Step 2
│   ├── affected/
│   │   └── bottle/
│   │       └── set1/
│   │           ├── IMG_0001.MOV            # camera A
│   │           ├── IMG_0002.MOV            # camera B
│   │           ├── IMG_0003.MOV            # camera C
│   │           ├── IMG_0001_landmarks_v2.csv  # produced by Step 5
│   │           ├── IMG_0002_landmarks_v2.csv  # produced by Step 5
│   │           ├── IMG_0003_landmarks_v2.csv  # produced by Step 5
│   │           ├── Unfiltered_Raw.csv         # produced by Step 7
│   │           ├── Unfiltered_Strict.csv
│   │           ├── Raw.csv
│   │           ├── Strict.csv
│   │           ├── Valid_Frame_Rate.csv
│   │           ├── Reprojection_Analysis_Report.txt    # Step 8
│   │           ├── Anatomical_Comparison_Report.csv    # Step 9
│   │           └── Single_Anatomical_Report.csv        # Step 10
│   └── unaffected/...
└── L02/...
```

## Running the pipeline (one trial)

The example below uses placeholder paths under `/path/to/project/L01/...`.
Replace with your own paths.

```bash
TRIAL=/path/to/project/L01/affected/bottle/set1
CALIB=/path/to/project/L01/calibration/stereo_camera_data_synced.npz
MODEL=/path/to/hand_landmarker.task

# Step 2 — calibration (run once per participant)
python calibration.py \
  --video-a "$TRIAL/../../../calibration/camera_a.MOV" \
  --video-b "$TRIAL/../../../calibration/camera_b.MOV" \
  --video-c "$TRIAL/../../../calibration/camera_c.MOV" \
  --output  "$CALIB"

# Step 5 — 2D landmark extraction (one call per camera)
for V in "$TRIAL"/IMG_*.MOV; do
  python video_to_csv.py --video "$V" --model "$MODEL"
done

# Step 6 — temporal synchronisation
# Note: the script prints SYNC_TIME_A/B/C; copy them into the next call.
python time_sync.py \
  --csv-a "$TRIAL/IMG_0001_landmarks_v2.csv" \
  --csv-b "$TRIAL/IMG_0002_landmarks_v2.csv" \
  --csv-c "$TRIAL/IMG_0003_landmarks_v2.csv" \
  --calib "$CALIB"

# Step 7 — 3D reconstruction (three-camera primary + two-camera fallback)
python data_integration.py \
  --csv-a   "$TRIAL/IMG_0001_landmarks_v2.csv" \
  --csv-b   "$TRIAL/IMG_0002_landmarks_v2.csv" \
  --csv-c   "$TRIAL/IMG_0003_landmarks_v2.csv" \
  --calib   "$CALIB" \
  --sync-a  0.00000 \
  --sync-b  0.16701 \
  --sync-c  0.23188

# Step 8 — reprojection error (Route A, Unfiltered_Raw)
python reprojection.py \
  --csv-3d  "$TRIAL/Unfiltered_Raw.csv" \
  --csv-a   "$TRIAL/IMG_0001_landmarks_v2.csv" \
  --csv-b   "$TRIAL/IMG_0002_landmarks_v2.csv" \
  --csv-c   "$TRIAL/IMG_0003_landmarks_v2.csv" \
  --calib   "$CALIB" \
  --sync-a  0.00000 --sync-b 0.16701 --sync-c 0.23188

# Step 9 — anatomical 14-segment consistency
python anatomical_check.py \
  --csv-raw    "$TRIAL/Unfiltered_Raw.csv" \
  --csv-strict "$TRIAL/Unfiltered_Strict.csv"

# Step 10 — monocular baseline (run separately for each camera)
python single_anatomical_check.py \
  --csv-single "$TRIAL/IMG_0001_landmarks_v2.csv"
python single_anatomical_check.py \
  --csv-single "$TRIAL/IMG_0002_landmarks_v2.csv"
python single_anatomical_check.py \
  --csv-single "$TRIAL/IMG_0003_landmarks_v2.csv"

# Step 11 — append trial-wise 14-segment means to the reliability database
# (run once per (subject, condition) pair, with Trial 1 and Trial 2 paths)
DB=/path/to/project/ICC_Database_14Pairs.csv
python database.py \
  --subject-id  L01 \
  --condition   Paretic_Bottle \
  --trial1      "$TRIAL/Strict.csv" \
  --trial2      "/path/to/project/L01/affected/bottle/set2/Strict.csv" \
  --db-path     "$DB"

# Step 12 — compute ICC, SEM, MDC95 from the database
# Default: per-condition output (one ICC per (Condition, Segment))
python icc.py \
  --db-path "$DB" \
  --output  /path/to/project/Reliability_Results_PerCondition.csv

# To reproduce the manuscript Table 2 (pooled across conditions, taking the
# first occurrence of any case-collision so that uppercase PARETIC_Bottle
# duplicates are excluded):
python icc.py \
  --db-path "$DB" \
  --output  /path/to/project/Reliability_Results_Table2.csv \
  --pool-conditions \
  --on-duplicates first
```

## Algorithmic note: hierarchical 3-camera + 2-camera selection

`data_integration.py` implements the
hierarchical selection rule described in the manuscript Methods:

```python
# from select_best_combination():
valid_candidates.sort(key=lambda x: (-x['n'], x['err']))
```

The primary sort key (`-n`, descending) ensures that the three-camera (ABC)
candidate is adopted whenever it satisfies both the anatomical-length and
reprojection-error constraints. Only when ABC fails the constraint screen
does the algorithm fall back to the two-camera combination (AB, AC, or BC)
with the lowest reprojection error among those satisfying the same two
constraints. Frames for which no eligible combination exists are flagged
as *rescue* frames.

This rule is the algorithmic core of the protocol; do not change the sort
key without also updating the manuscript Methods, the Limitations section
(circular-validation paragraph), the protocol Step 7-5/7-6, and Figure 2.

## Output language

The public scripts use English filenames, docstrings, comments, and log messages.
Internal Japanese handoff notes were removed from this release copy.

## Publication-oriented changes

The release version preserves the analysis workflow while making the code
portable for public reuse:

1. **Hard-coded paths removed.** All inputs and outputs are passed via
   `argparse` flags; no script contains a personally-identifiable path.
2. **`exit()` replaced with `RuntimeError` / `FileNotFoundError`** so that
   callers and unit tests can handle errors programmatically.
3. **English-only public code.** Console output, comments, and docstrings are
   in English.
4. **Environment auto-switching removed.** Users are expected to manage the
   environment via the provided `requirements.txt`.
5. **Comments explicitly flag the algorithmic core** (the hierarchical
   selection sort key in Step 7) so that downstream users do not silently
   change the rule.
6. **`mm_per_px` rationale is documented** in both Step 7 (where the
   working-distance `baseline × 2.0` assumption is first applied) and
   Step 8 (where the same value is propagated into the sensitivity
   analysis with the ±30 % envelope).
7. **The Step-9 vs Step-10 filter strategy is documented inline**:
   the 6.0 Hz filter is applied only in Route B of Step 7; the 2.0 Hz
   filter is applied only once in Step 9 / Step 10 directly to the
   Route-A Unfiltered output. The two filters are never cascaded on the
   same signal.

## Reproducing the validation tables

Combining the outputs of these scripts across all 25 pilot trials
reproduces the two main tables of the manuscript:

- **Table 1** (14-segment mean CV by reconstruction condition) is built
  from `anatomical_check.py` (three-camera-primary Strict CV)
  and `single_anatomical_check.py` (per-camera monocular CV).
- **Table 2** (segment-wise ICC, SEM, MDC95) is built from the
  `database.py` and `icc.py` scripts (Steps 11–12), which consume
  `Strict.csv` from this pipeline.

The reprojection-error number (`4.9 ± 0.9 mm`) reported in the abstract
is the mean across the 25 trials of the value printed by
`reprojection.py`.

## Citation

If you use these scripts, please cite both the protocol article and
MediaPipe Hands:

> Zhang F, Bazarevsky V, Vakunov A, Tkachenka A, Sung G, Chang CL, et al.
> *MediaPipe Hands: on-device real-time hand tracking.*
> arXiv:2006.10214 [cs.CV]. 2020.

> [Author et al.] (2026). *Three-view synchronized smartphone workflow
> for markerless 3D reconstruction of reach-and-grasp kinematics in
> post-stroke hemiparesis.* PLOS ONE (Lab Protocol).
