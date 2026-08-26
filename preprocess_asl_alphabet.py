"""
preprocess_asl_alphabet.py -- converts the Kaggle "asl-alphabet" image
dataset into a landmarks CSV, in the exact same format collect_data.py
produces for word signs. This lets the alphabet classifier reuse the same
generic training script and feature format as the rest of SignBridge.

Before running:
  1. Extract the downloaded dataset zip somewhere on disk.
  2. Open config.py and set ALPHABET_DATASET_DIR to the folder that directly
     contains the letter subfolders (A/, B/, C/, ... del/, nothing/, space/).
  3. Make sure setup_model.py has already been run (needs models/hand_landmarker.task).

Run:
    python preprocess_asl_alphabet.py

This samples config.ALPHABET_SAMPLES_PER_CLASS images per letter (not the
full ~3000/class -- landmark features need far less data than raw-pixel
CNNs, and this keeps preprocessing time reasonable). Images where no hand
is detected are skipped and counted.
"""

import glob
import logging
import os
import random

import cv2
import pandas as pd

import config
from hand_tracker import HandTracker, ImageHandTracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("signbridge.preprocess_alphabet")


def find_letter_folders(dataset_dir):
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(
            f"ALPHABET_DATASET_DIR not found: {dataset_dir}\n"
            "Edit config.py and point ALPHABET_DATASET_DIR at the folder "
            "containing the letter subfolders (A, B, C, ... del, nothing, space)."
        )
    folders = sorted(
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    )
    if not folders:
        raise FileNotFoundError(
            f"No subfolders found inside {dataset_dir}. "
            "Double-check ALPHABET_DATASET_DIR points at the right level -- "
            "the Kaggle zip sometimes nests an extra 'asl_alphabet_train' folder."
        )
    return folders


def main():
    letters = find_letter_folders(config.ALPHABET_DATASET_DIR)
    logger.info("Found %d classes: %s", len(letters), letters)

    rows = []
    skipped_total = 0

    with ImageHandTracker() as tracker:
        for letter in letters:
            folder = os.path.join(config.ALPHABET_DATASET_DIR, letter)
            image_paths = (
                glob.glob(os.path.join(folder, "*.jpg"))
                + glob.glob(os.path.join(folder, "*.jpeg"))
                + glob.glob(os.path.join(folder, "*.png"))
            )

            if not image_paths:
                logger.warning("No images found for class '%s' -- skipping.", letter)
                continue

            random.seed(42)  # reproducible sample across runs
            sample = random.sample(
                image_paths, min(config.ALPHABET_SAMPLES_PER_CLASS, len(image_paths))
            )

            detected = 0
            skipped = 0
            for path in sample:
                img = cv2.imread(path)
                if img is None:
                    skipped += 1
                    continue

                result = tracker.process(img)
                if not result.hand_landmarks:
                    skipped += 1
                    continue

                # if two hands somehow detected in frame, just use the first
                feats = HandTracker.extract_features(result.hand_landmarks[0])
                row = {f"f{i}": v for i, v in enumerate(feats)}
                row["label"] = letter
                rows.append(row)
                detected += 1

            skipped_total += skipped
            logger.info(
                "  %-8s  %4d processed, %4d hands detected, %4d skipped (no hand found)",
                letter, len(sample), detected, skipped
            )

    if not rows:
        logger.error("No landmarks extracted at all -- check ALPHABET_DATASET_DIR and dataset structure.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(config.ALPHABET_CSV, index=False)
    logger.info(
        "Saved %d samples across %d classes to %s (%d images skipped overall, no hand detected)",
        len(df), df["label"].nunique(), config.ALPHABET_CSV, skipped_total
    )
    logger.info("Next: python train_model.py --alphabet")


if __name__ == "__main__":
    main()
