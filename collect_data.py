"""
collect_data.py -- fast dataset collection with burst auto-capture.

Instead of pressing a key once per frame (slow, tedious), you press a
sign's number key ONCE, get a 3-second countdown to get your hand into
position, then the script auto-captures ~60 frames over ~2 seconds while
you hold the pose (small natural movement is fine and actually helps).

Do this 3-4 times per sign, varying your hand's distance/angle/position
slightly each burst, and you'll have a solid dataset in a few minutes.

Keys:
  1 = hello   2 = thanks   3 = yes   4 = no   5 = please
  q = quit and save
  r = remove the last burst (if you messed one up)

Run:
    python collect_data.py
"""

import csv
import logging
import os
import time

import cv2

import config
from camera import VideoStream, CameraError
from hand_tracker import HandTracker, MODEL_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("signbridge.collect_data")

FEATURE_LEN = 63  # from HandTracker.extract_features


def load_existing_counts():
    counts = {sign: 0 for sign in config.VOCAB}
    if os.path.exists(config.DATASET_CSV):
        with open(config.DATASET_CSV, "r", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)  # header
            for row in reader:
                if row and row[-1] in counts:
                    counts[row[-1]] += 1
    return counts


def ensure_csv_header():
    if not os.path.exists(config.DATASET_CSV):
        with open(config.DATASET_CSV, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([f"f{i}" for i in range(FEATURE_LEN)] + ["label"])


def append_rows(rows):
    with open(config.DATASET_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def main():
    if not os.path.exists(MODEL_PATH):
        logger.error("Hand landmark model not found. Run: python setup_model.py")
        return

    ensure_csv_header()
    counts = load_existing_counts()

    try:
        stream = VideoStream().open()
    except CameraError as e:
        logger.error(str(e))
        return

    last_burst_size = 0  # for the "remove last burst" undo

    with HandTracker() as tracker:
        try:
            while True:
                ok, frame = stream.read()
                if not ok:
                    logger.warning("Camera read failed.")
                    break

                results = tracker.process(frame)
                frame = tracker.draw(frame, results)

                # HUD
                y = 25
                cv2.putText(frame, "Press number to record a burst | q=quit | r=undo last",
                            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                y += 25
                for key, sign in config.VOCAB_KEYS.items():
                    cv2.putText(frame, f"[{key}] {sign}: {counts[sign]} samples",
                                (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2)
                    y += 22

                cv2.imshow("SignBridge - Dataset Collection", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("r"):
                    if last_burst_size > 0 and os.path.exists(config.DATASET_CSV):
                        with open(config.DATASET_CSV, "r") as f:
                            lines = f.readlines()
                        removed_label = lines[-1].strip().split(",")[-1] if len(lines) > 1 else None
                        lines = lines[:-last_burst_size] if len(lines) > last_burst_size else lines[:1]
                        with open(config.DATASET_CSV, "w") as f:
                            f.writelines(lines)
                        if removed_label in counts:
                            counts[removed_label] = max(0, counts[removed_label] - last_burst_size)
                        logger.info("Removed last burst (%d samples).", last_burst_size)
                        last_burst_size = 0

                elif key < 256 and chr(key) in config.VOCAB_KEYS:
                    sign = config.VOCAB_KEYS[chr(key)]
                    _run_burst(stream, tracker, sign, frame.copy())
                    counts[sign] += config.SAMPLES_PER_BURST
                    last_burst_size = config.SAMPLES_PER_BURST
        finally:
            stream.close()
            cv2.destroyAllWindows()

    logger.info("Final counts: %s", counts)
    logger.info("Dataset saved to %s", config.DATASET_CSV)
    total = sum(counts.values())
    if total < 30:
        logger.warning(
            "Only %d total samples collected -- consider a few more bursts "
            "per sign for a more reliable classifier.", total
        )


def _run_burst(stream, tracker, sign, last_frame):
    """Countdown, then capture SAMPLES_PER_BURST frames of hand landmarks."""
    # countdown
    start = time.time()
    while time.time() - start < config.BURST_COUNTDOWN_SEC:
        ok, frame = stream.read()
        if not ok:
            frame = last_frame.copy()
        remaining = config.BURST_COUNTDOWN_SEC - (time.time() - start)
        cv2.putText(frame, f"Get ready: {sign.upper()}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        cv2.putText(frame, f"{remaining:.1f}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 200, 255), 3)
        cv2.imshow("SignBridge - Dataset Collection", frame)
        cv2.waitKey(1)

    # capture burst
    rows = []
    captured = 0
    while captured < config.SAMPLES_PER_BURST:
        ok, frame = stream.read()
        if not ok:
            continue
        results = tracker.process(frame)
        if results.hand_landmarks:
            feats = HandTracker.extract_features(results.hand_landmarks[0])
            rows.append(list(feats) + [sign])
            captured += 1

        frame = tracker.draw(frame, results)
        cv2.putText(frame, f"RECORDING {sign.upper()}: {captured}/{config.SAMPLES_PER_BURST}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("SignBridge - Dataset Collection", frame)
        cv2.waitKey(1)

    append_rows(rows)
    logger.info("Captured %d samples for '%s'.", len(rows), sign)


if __name__ == "__main__":
    main()
