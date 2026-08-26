"""
wlasl_extract_sequences.py -- Step 2 of the WLASL word-model pipeline.

Reuses your existing HandTracker.extract_features() (the same 63-length,
translation/scale-normalized feature vector used by the RandomForest
pipeline) but applies it per-frame across each video clip. Each clip
becomes a (WLASL_SEQ_LEN, 63) sequence -- resampled to a fixed number of
frames so every clip has the same shape.

Uses the start/end frame numbers from wlasl_selected.json (sourced from
the dataset's own action=[class_id, start_frame, end_frame] annotation) to
trim each clip to just the sign itself, instead of processing the whole
video -- most WLASL clips have a few frames of stillness before/after the
actual sign, which this skips.

Frames where no hand is detected reuse the last-seen landmark vector (or a
zero vector if no hand has been seen yet) so the sequence stays a fixed
length without gaps.

Run:
    python wlasl_extract_sequences.py
"""

import json
import logging
import os

import cv2
import numpy as np

import config
from hand_tracker import HandTracker, ImageHandTracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("signbridge.wlasl_extract")

FEATURE_LEN = 63


def find_video_path(video_id):
    for base in (config.WLASL_VIDEOS_DIR, os.path.join(config.DATA_DIR, "wlasl_full")):
        for ext in (".mp4", ".mkv", ".webm"):
            p = os.path.join(base, video_id + ext)
            if os.path.exists(p):
                return p
    return None


def read_trimmed_frames(video_path, start_frame, end_frame):
    """Reads frames [start_frame, end_frame) from the video. end_frame of -1 means 'to the end'."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start = max(0, start_frame - 1) if start_frame else 0  # dataset frame numbers are 1-indexed
    end = total if (end_frame is None or end_frame == -1) else min(end_frame, total)
    if end <= start:
        end = total

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(max(end - start, 0)):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        # fallback: trimming produced nothing usable, just read the whole video
        cap = cv2.VideoCapture(video_path)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()

    return frames


def extract_clip_sequence(frames, tracker):
    """frames: list of BGR images -> (WLASL_SEQ_LEN, 63) array, or None if too few hand frames."""
    if not frames:
        return None

    idxs = np.linspace(0, len(frames) - 1, config.WLASL_SEQ_LEN).astype(int)

    sequence = np.zeros((config.WLASL_SEQ_LEN, FEATURE_LEN), dtype=np.float32)
    last_seen = None
    hand_frame_count = 0

    for i, idx in enumerate(idxs):
        result = tracker.process(frames[idx])
        if result.hand_landmarks:
            feats = HandTracker.extract_features(result.hand_landmarks[0])
            sequence[i] = feats
            last_seen = feats
            hand_frame_count += 1
        elif last_seen is not None:
            sequence[i] = last_seen

    if hand_frame_count < config.WLASL_MIN_HAND_FRAMES:
        return None

    return sequence


def main():
    if not os.path.exists(config.WLASL_SELECTED_JSON):
        logger.error("Run wlasl_filter_glosses.py first -- %s not found.", config.WLASL_SELECTED_JSON)
        return

    with open(config.WLASL_SELECTED_JSON, "r", encoding="utf-8") as f:
        selected = json.load(f)

    X, y = [], []
    total_clips = sum(len(entries) for entries in selected.values())
    processed, missing, rejected = 0, 0, 0

    with ImageHandTracker() as tracker:
        for gloss, entries in selected.items():
            gloss_ok = 0
            for entry in entries:
                video_id = entry["video_id"]
                video_path = find_video_path(video_id)
                if video_path is None:
                    missing += 1
                    continue

                frames = read_trimmed_frames(video_path, entry.get("start"), entry.get("end"))
                seq = extract_clip_sequence(frames, tracker)
                processed += 1
                if seq is None:
                    rejected += 1
                    continue

                X.append(seq)
                y.append(gloss)
                gloss_ok += 1

                if processed % 50 == 0:
                    logger.info("Processed %d/%d clips...", processed, total_clips)

            logger.info("  %-15s %d/%d usable clips", gloss, gloss_ok, len(entries))

    if not X:
        logger.error("No usable sequences extracted -- check that videos actually downloaded.")
        return

    X = np.stack(X)          # (N, WLASL_SEQ_LEN, 63)
    y = np.array(y)           # (N,)

    np.savez_compressed(config.WLASL_SEQUENCES_NPZ, X=X, y=y)
    logger.info(
        "Saved %d sequences across %d glosses to %s (%d missing videos, %d rejected -- too few hand frames)",
        len(X), len(set(y.tolist())), config.WLASL_SEQUENCES_NPZ, missing, rejected,
    )
    logger.info("Next: python train_word_model.py")


if __name__ == "__main__":
    main()