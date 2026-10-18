# Markerless 3D hand kinematics — analysis pipeline

This directory contains the public Python scripts supporting the revised
PLOS ONE Lab Protocol manuscript:

> Tobishima H, et al. (2026). *Three-view synchronized smartphone workflow for
> markerless three-dimensional reconstruction of reach-and-grasp kinematics in
> post-stroke hemiparesis*. PLOS ONE (Lab Protocol).

Current protocols.io record:
https://dx.doi.org/10.17504/protocols.io.x54v9qxk1l3e/v1

The scripts correspond to the software-based steps of S1 Protocol. Steps 1,
3, and 4 are operator procedures without software. The archive contains the
public protocol scripts only; source videos and participant-identifying
materials are not included.

The revised manuscript analyses 24 trials. Because the pilot study did not
include an independent reference system, the outputs characterize internal
geometric consistency, segment-length stability, frame retention, fallback
behavior, missing-data continuity, and exploratory same-day repeatability.
They do not establish criterion validity, anatomical landmark accuracy, or
validity of derived joint kinematics.

## Files in this archive

| File | Protocol step and purpose |
|---|---|
| `calibration.py` | Step 2: three-camera calibration using checkerboard videos |
| `video_to_csv.py` | Step 5: per-camera 2D hand-landmark extraction with MediaPipe Hand Landmarker |
| `time_sync.py` | Step 6: temporal synchronization by ray-distance minimization |
| `data_integration.py` | Step 7: frame-level 3D reconstruction with three-camera primary selection and two-camera fallback |
| `reprojection.py` | Step 8: post-reconstruction reprojection-disagreement analysis and working-distance sensitivity |
| `anatomical_check.py` | Step 9: 14-segment length stability for Raw and Strict routes |
| `single_anatomical_check.py` | Step 10: monocular relative-coordinate baseline for 14-segment CV |
| `database.py` | Step 11: construction of the paired-trial repeatability database |
| `icc.py` | Step 12: exploratory ICC(2,1), 95% CI, SEM, and MDC95 |
| `protocol_io_public.txt` | Public text corresponding to the protocols.io procedure |
| `requirements.txt` | Compatible Python dependency ranges |
| `LICENSE` | MIT License for the source code and associated software documentation |

## Installation

### 1. Create a virtual environment

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

On Windows:

```text
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The revised analysis was rerun using the following exact environment:

- Python 3.13.16
- mediapipe 0.10.32
- opencv-contrib-python-headless 4.12.0.88
- numpy 2.5.3
- pandas 3.0.5
- scipy 1.18.1
- pingouin 0.5.5

The compatible package ranges are listed in `requirements.txt`.

### Known incompatibilities

- **OpenCV 5.0 is incompatible with `calibration.py`.** The checkerboard-corner
  array shape differs from the shape expected by the released script. Use a
  compatible OpenCV 4.12-series installation to reproduce the reported
  analysis.
- **pingouin 0.7 is incompatible with `icc.py`.** The ICC result-column names
  differ from those expected by the released script. Use a compatible
  pingouin 0.5-series installation.

## MediaPipe model file

Step 5 requires the MediaPipe Hand Landmarker model file:

```text
hand_landmarker.task
```

The pilot analysis used the `float16/1` model. Download it from the official
MediaPipe model storage location:

```bash
curl -L \
  -o hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

The model file is not redistributed in this archive and is not covered by the
MIT License included with this repository.

## Step 5 settings used for the pilot analysis

The pilot dataset was processed with the following thresholds:

```text
--min-detection-confidence 0.3
--min-presence-confidence 0.3
--min-tracking-confidence 0.3
```

Use these values to reproduce the reported pilot analysis. Changing the
thresholds may alter landmark availability, camera-subset selection, frame
retention, missing-data patterns, and downstream results.

## Recommended working-directory layout

The scripts accept paths through command-line arguments and do not require a
fixed directory layout. The following structure is recommended:

```text
project/
├── P1/
│   ├── calibration/
│   │   ├── camera_a.MOV
│   │   ├── camera_b.MOV
│   │   ├── camera_c.MOV
│   │   └── calibration.npz
│   ├── paretic/
│   │   ├── bottle/
│   │   │   ├── set1/
│   │   │   └── set2/
│   │   └── ball/
│   │       ├── set1/
│   │       └── set2/
│   └── non_paretic/
│       ├── bottle/
│       └── ball/
├── P2/
├── P3/
└── ICC_Database_14Pairs.csv
```

Source videos are not part of the public archive because they contain
potentially identifiable participant information.

## Example workflow for one trial

Replace the placeholder paths and synchronization offsets with the values for
the trial being processed.

```bash
TRIAL=/path/to/project/P1/paretic/bottle/set1
CALIB=/path/to/project/P1/calibration/calibration.npz
MODEL=/path/to/hand_landmarker.task
```

### Step 2 — camera calibration

Run once per recording session after fixing the camera arrangement.

```bash
python calibration.py \
  --video-a /path/to/calibration/camera_a.MOV \
  --video-b /path/to/calibration/camera_b.MOV \
  --video-c /path/to/calibration/camera_c.MOV \
  --output "$CALIB"
```

The revised protocol specifies the following calibration acceptance criteria:

- at least 30 simultaneous checkerboard frames;
- intrinsic calibration RMS no greater than 2.5 pixels; and
- stereo calibration RMS no greater than 3.0 pixels at 1080p.

### Step 5 — 2D landmark extraction

Run once for each camera video.

```bash
python video_to_csv.py \
  --video "$TRIAL/camera_a.MOV" \
  --model "$MODEL" \
  --output "$TRIAL/camera_a_landmarks.csv" \
  --min-detection-confidence 0.3 \
  --min-presence-confidence 0.3 \
  --min-tracking-confidence 0.3
```

Repeat for Cameras B and C.

### Step 6 — temporal synchronization

```bash
python time_sync.py \
  --csv-a "$TRIAL/camera_a_landmarks.csv" \
  --csv-b "$TRIAL/camera_b_landmarks.csv" \
  --csv-c "$TRIAL/camera_c_landmarks.csv" \
  --calib "$CALIB"
```

The script reports `SYNC_TIME_A`, `SYNC_TIME_B`, and `SYNC_TIME_C`. Supply
those values to Steps 7 and 8.

### Step 7 — 3D reconstruction

```bash
python data_integration.py \
  --csv-a "$TRIAL/camera_a_landmarks.csv" \
  --csv-b "$TRIAL/camera_b_landmarks.csv" \
  --csv-c "$TRIAL/camera_c_landmarks.csv" \
  --calib "$CALIB" \
  --sync-a 0.00000 \
  --sync-b <SYNC_TIME_B> \
  --sync-c <SYNC_TIME_C>
```

### Step 8 — reprojection disagreement

```bash
python reprojection.py \
  --csv-3d "$TRIAL/Unfiltered_Raw.csv" \
  --csv-a "$TRIAL/camera_a_landmarks.csv" \
  --csv-b "$TRIAL/camera_b_landmarks.csv" \
  --csv-c "$TRIAL/camera_c_landmarks.csv" \
  --calib "$CALIB" \
  --sync-a 0.00000 \
  --sync-b <SYNC_TIME_B> \
  --sync-c <SYNC_TIME_C>
```

### Step 9 — segment-length stability

```bash
python anatomical_check.py \
  --csv-raw "$TRIAL/Unfiltered_Raw.csv" \
  --csv-strict "$TRIAL/Unfiltered_Strict.csv"
```

### Step 10 — monocular relative-coordinate baselines

Run separately for Cameras A, B, and C.

```bash
python single_anatomical_check.py \
  --csv-single "$TRIAL/camera_a_landmarks.csv" \
  --output "$TRIAL/Single_Anatomical_Report_A.csv"
```

### Steps 11–12 — exploratory repeatability

```bash
DB=/path/to/project/ICC_Database_14Pairs.csv

python database.py \
  --subject-id P1 \
  --condition Paretic_Bottle \
  --trial1 /path/to/set1/Strict.csv \
  --trial2 /path/to/set2/Strict.csv \
  --db-path "$DB"

python icc.py \
  --db-path "$DB" \
  --output /path/to/Reliability_Results_PerCondition.csv

python icc.py \
  --db-path "$DB" \
  --output /path/to/Reliability_Results_Pooled.csv \
  --pool-conditions
```

The pooled exploratory analysis contains 12 participant-condition units nested
within three independent participants. The 12 units must not be interpreted as
12 independent participants.

## Hierarchical camera-subset selection

`data_integration.py` applies frame-level camera-subset selection. Eligible
three-camera reconstruction is preferred. If the ABC candidate is ineligible,
the eligible two-camera candidate with the lowest reprojection error is used.
The implementation prioritizes camera count and then error:

```python
valid_candidates.sort(key=lambda x: (-x["n"], x["err"]))
```

If no candidate passes the gates but at least one candidate can be calculated,
the sample is classified as a rescue sample. The Raw route retains the
calculable candidate with the lowest reprojection error, whereas the Strict
route assigns missing values. If no candidate can be calculated, both routes
contain missing values.

Do not alter the selection rule without updating the manuscript Methods and
Limitations, S1 Protocol, the relevant supporting tables, and Fig 2.

## Missing-data and filtering sequence

For zero-phase filtering, missing values are handled in this order:

1. temporarily interpolate the missing data required for filtering;
2. apply the Butterworth filter using `filtfilt`; and
3. restore the original missing positions in the Strict output.

The 6.0-Hz filter is used for the Route-B kinematic and repeatability outputs.
The 2.0-Hz filter is applied once to the Route-A outputs for segment-length
stability and the monocular comparison. The two filters are not cascaded on
the same signal.

## Revised analysis and publication outputs

The revised manuscript values were generated with a separate rerun workflow
maintained by the study team. The rerun sequence was:

```text
run_participant.py
→ aggregate.py
→ sensitivity.py / undistort_variant.py / reproj_pinhole.py
→ run_icc.py
→ summarize.py
→ results/summary.json
```

`results/summary.json` was used by the manuscript-, response-, supporting-
information-, dataset-, and figure-generation scripts. Those rerun and
document-generation scripts are not contained in this public protocol-script
archive. The public archive should therefore not be described as containing
`analysis_rerun/` or `summary.json` unless those files are added before
publication.

## Revised findings and implementation disclosures

The revised manuscript reports that:

- three-view reconstruction had approximately 30% lower segment-length CV
  than the average monocular condition, but did not have lower CV than the
  post hoc best-performing monocular view (`P = 0.16`);
- selected two-camera candidates had a reprojection error of 4.4 mm, whereas
  rejected ABC candidates had an error of 21.7 mm, illustrating the optimistic
  selection effect;
- the two oblique-camera devices changed camera positions in Session 2, and
  one Session 2 recording used an ultra-wide lens; and
- the previously described nonlinear least-squares refinement was removed
  because it was not implemented in the released code.

The monocular comparison is a relative-coordinate segment-stability baseline,
not a metric monocular reconstruction or an estimate of anatomical accuracy.

Do not reuse superseded claims from the original submission, including the old
25-trial summary, the former 4.9 +/- 0.9 mm abstract value, the claim that
three-view reconstruction outperformed the post hoc best monocular view, or
the nonexistent nonlinear-refinement step.

## Output language and portability

The public scripts use English filenames, comments, docstrings, and log
messages. Inputs and outputs are supplied through command-line flags. The
public files should not contain participant-identifying absolute paths or
automatic environment switching.

## Data and privacy

This archive contains public protocol scripts only. Source videos, audio,
participant-linkage files, and other potentially identifying materials are not
included.

## License

The source code and associated software documentation are licensed under the
MIT License. See `LICENSE`.

The MediaPipe model is not covered by this archive's MIT License and is not
redistributed in the archive.

## Related records and citation

- Previous Zenodo record: https://doi.org/10.5281/zenodo.20021226
- Updated version-specific Zenodo DOI: 10.5281/zenodo.23335838
- Current protocols.io record:
  https://dx.doi.org/10.17504/protocols.io.x54v9qxk1l3e/v1

If protocols.io version 2 is published before the Zenodo update, add the
version-2 DOI here. Otherwise, retain the current v1 DOI and update the
protocol citation at proof stage, as stated in the response letter.

For reproducibility, cite the version-specific Zenodo DOI used for the revised
submission. Replace the Zenodo placeholder before publishing this README and
before resubmission.

Suggested software citation, pending the new Zenodo version:

> Tobishima H. Markerless 3D hand kinematics analysis pipeline. Zenodo. 2026.
> doi: 10.5281/zenodo.23335838.

Please also cite MediaPipe Hands:

> Zhang F, Bazarevsky V, Vakunov A, Tkachenka A, Sung G, Chang C-L, et al.
> MediaPipe Hands: on-device real-time hand tracking. arXiv:2006.10214. 2020.
