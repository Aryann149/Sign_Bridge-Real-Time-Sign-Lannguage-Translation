"""
hand_tracker.py -- MediaPipe Hands wrapper, built on the modern MediaPipe
TASKS API (HandLandmarker) rather than the legacy `mp.solutions` API.

Why Tasks API and not `mp.solutions.hands` (the version in every tutorial):
recent mediapipe pip builds for Windows/newer Python (0.10.3x, which is what
pip resolves for Python 3.11+) have broken or removed `mp.solutions`
entirely -- see github.com/google-ai-edge/mediapipe issues #6200, #6204,
#6241, #6261. Tasks API is the actively maintained replacement and doesn't
touch that broken module at all.

This needs a one-time model file download -- run setup_model.py once before
using this module (main.py checks for it and tells you if it's missing).

Responsibilities:
  1. Detect up to N hands per frame.
  2. Draw the 21-point skeleton overlay for debugging/demo purposes.
  3. Produce a flat, normalized feature vector per hand suitable for the
     classifier we train in a later step (dataset collection script will
     import `extract_features` directly).
"""

import logging
import os
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

import config

logger = logging.getLogger("signbridge.hand_tracker")

MODEL_PATH = os.path.join(config.BASE_DIR, "models", "hand_landmarker.task")

# 21-point hand connections (same topology MediaPipe's legacy drawing_utils
# used) -- defined by hand ourselves since drawing_utils/HAND_CONNECTIONS
# lived under the now-broken mp.solutions module.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm base
]


class HandTracker:
    def __init__(self, max_hands=None, det_conf=None, track_conf=None):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Hand landmark model not found at {MODEL_PATH}.\n"
                "Run this once to download it:\n"
                "    python setup_model.py"
            )

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.VIDEO,
            num_hands=max_hands or config.MAX_NUM_HANDS,
            min_hand_detection_confidence=det_conf or config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=track_conf or config.MIN_TRACKING_CONFIDENCE,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._start_time = time.time()

    def process(self, frame_bgr):
        """
        Runs detection on a single BGR frame (as read from OpenCV).
        Returns the HandLandmarkerResult (has .hand_landmarks and
        .handedness lists, indexed per detected hand).
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        timestamp_ms = int((time.time() - self._start_time) * 1000)
        return self._landmarker.detect_for_video(mp_image, timestamp_ms)

    def draw(self, frame_bgr, results):
        """Draws the hand skeleton + connections onto frame_bgr in place."""
        if not results.hand_landmarks:
            return frame_bgr

        h, w = frame_bgr.shape[:2]

        for hand_landmarks, handedness in zip(results.hand_landmarks, results.handedness):
            pts_px = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

            for a, b in HAND_CONNECTIONS:
                cv2.line(frame_bgr, pts_px[a], pts_px[b], (0, 200, 0), 2)
            for x, y in pts_px:
                cv2.circle(frame_bgr, (x, y), 4, (0, 120, 255), -1)

            label = handedness[0].category_name  # "Left" / "Right"
            score = handedness[0].score
            x_min = min(p[0] for p in pts_px)
            y_min = min(p[1] for p in pts_px)
            cv2.putText(
                frame_bgr,
                f"{label} {score:.2f}",
                (x_min, max(y_min - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 120),
                2,
            )
        return frame_bgr

    @staticmethod
    def extract_features(hand_landmarks):
        """
        Converts one hand's 21 (x, y, z) landmarks (a list of NormalizedLandmark,
        as found in results.hand_landmarks[i]) into a normalized,
        translation- and scale-invariant 63-length feature vector.

        Normalization strategy:
          - Translate so the wrist (landmark 0) is the origin.
          - Scale by the distance from wrist to middle-finger MCP (landmark 9)
            so hand size / distance-from-camera doesn't affect the features.
        This is the same feature vector the dataset collector and the
        classifier will both use -- keep them in sync if you change this.
        """
        pts = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32
        )
        origin = pts[0].copy()
        pts -= origin

        scale = np.linalg.norm(pts[9])
        if scale < 1e-6:
            scale = 1e-6
        pts /= scale

        return pts.flatten()  # shape (63,)

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class ImageHandTracker:
    """
    Same idea as HandTracker, but for one-off STATIC images (a folder of
    unrelated JPGs, e.g. the ASL alphabet dataset) rather than a live video
    stream. HandLandmarker's VIDEO mode requires monotonically increasing
    timestamps between frames of the *same* sequence -- that assumption
    breaks when you're processing thousands of independent photos, so this
    uses IMAGE running mode instead (a fresh detection per call, no
    inter-frame tracking state).
    """

    def __init__(self, max_hands=None, det_conf=None, track_conf=None):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Hand landmark model not found at {MODEL_PATH}.\n"
                "Run this once to download it:\n"
                "    python setup_model.py"
            )

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.IMAGE,
            num_hands=max_hands or config.MAX_NUM_HANDS,
            min_hand_detection_confidence=det_conf or config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=track_conf or config.MIN_TRACKING_CONFIDENCE,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def process(self, image_bgr):
        """Runs detection on a single standalone BGR image (e.g. cv2.imread output)."""
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        return self._landmarker.detect(mp_image)

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
