#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
video_to_csv.py

Per-camera 2D hand landmark extraction with MediaPipe Hands (Tasks API v2).

Description (English):
    This script processes a single video at 30 fps with the MediaPipe Hands
    Tasks API (RunningMode.VIDEO). For each frame, the 21 hand landmarks
    are extracted as pixel coordinates (x, y) and a relative depth value (z).
    Frames where no hand is detected receive NaN coordinates and visibility 0.

    The output CSV is the input expected by time_sync.py and
    data_integration.py downstream.

Reference:
    Zhang F, Bazarevsky V, Vakunov A, Tkachenka A, Sung G, Chang CL, et al.
    MediaPipe Hands: on-device real-time hand tracking. arXiv:2006.10214 [cs.CV]. 2020.

    [Author et al.] (2026). Three-view synchronized smartphone workflow for
    markerless 3D reconstruction of reach-and-grasp kinematics in post-stroke
    hemiparesis. PLOS ONE.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

import cv2
import numpy as np
import pandas as pd

NUM_HAND_LANDMARKS = 21


def run_hand_tracking(
    video_path: str,
    model_path: str,
    output_csv: str,
    num_hands: int = 1,
    min_detection_confidence: float = 0.5,
    min_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> None:
    """Extract 21 hand landmarks per frame from a video and persist to CSV."""
    # MediaPipe Tasks v2 imports are placed inside the function so that the
    # module can be imported (and CLI help inspected) without MediaPipe installed.
    try:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
    except ImportError as e:
        raise ImportError(
            "MediaPipe is not installed. Run: pip install mediapipe>=0.10"
        ) from e

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Download hand_landmarker.task from "
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task"
        )

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=min_detection_confidence,
        min_hand_presence_confidence=min_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    print(f"[mediapipe] Tracking: {os.path.basename(video_path)}")

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        rows = []
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

            pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            if not np.isfinite(pos_msec) or pos_msec <= 0:
                pos_msec = (frame_idx / fps) * 1000 if fps > 0 else 0.0
            timestamp_ms = int(round(pos_msec))

            detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

            row = {"frame": frame_idx, "time": timestamp_ms / 1000.0}

            if detection_result.hand_landmarks:
                # Use the first detected hand (num_hands=1 by default)
                hand_landmarks = detection_result.hand_landmarks[0]
                for i, lm in enumerate(hand_landmarks):
                    # MediaPipe returns normalised coordinates in [0, 1]
                    row[f"x_{i}"] = lm.x * width
                    row[f"y_{i}"] = lm.y * height
                    # z is a relative depth; we keep MediaPipe's convention
                    # of scaling by image width to make units roughly comparable
                    row[f"z_{i}"] = lm.z * width
                    # MediaPipe Tasks v2 does not expose per-landmark visibility
                    # in the public API, so we mark detected landmarks as 1.0
                    row[f"v_{i}"] = 1.0
            else:
                for i in range(NUM_HAND_LANDMARKS):
                    row[f"x_{i}"] = np.nan
                    row[f"y_{i}"] = np.nan
                    row[f"z_{i}"] = np.nan
                    row[f"v_{i}"] = 0.0

            rows.append(row)
            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"  ... {frame_idx} frames processed")

        cap.release()

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"[done] Landmark CSV saved to: {output_csv}")


def default_output_path(video_path: str) -> str:
    """Return <video_dir>/<basename>_landmarks_v2.csv."""
    save_dir = os.path.dirname(os.path.abspath(video_path))
    base = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join(save_dir, f"{base}_landmarks_v2.csv")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Per-camera 2D hand landmark extraction using MediaPipe Hands "
            "(S1 Protocol Step 5)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--video", required=True, help="Input video file")
    p.add_argument(
        "--model", required=True,
        help="Path to the MediaPipe hand_landmarker.task model file",
    )
    p.add_argument(
        "--output",
        help=(
            "Output CSV path. Defaults to <video_dir>/<basename>_landmarks_v2.csv"
        ),
    )
    p.add_argument("--num-hands", type=int, default=1)
    p.add_argument("--min-detection-confidence", type=float, default=0.5)
    p.add_argument("--min-presence-confidence", type=float, default=0.5)
    p.add_argument("--min-tracking-confidence", type=float, default=0.5)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    output_csv = args.output or default_output_path(args.video)

    try:
        run_hand_tracking(
            video_path=args.video,
            model_path=args.model,
            output_csv=output_csv,
            num_hands=args.num_hands,
            min_detection_confidence=args.min_detection_confidence,
            min_presence_confidence=args.min_presence_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        )
    except (FileNotFoundError, ImportError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
