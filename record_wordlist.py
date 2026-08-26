"""
record_wordlist.py -- automated version of record_own_clips.py: loops
through a FIXED list of words/phrases and records TAKES_PER_WORD bursts of
each, instead of you typing labels one at a time. Built to be resumable --
stop anytime (q to quit), run it again later, it picks up exactly where
you left off (skips words/takes already recorded).

Workflow per word:
  1. Shows "Next word: X -- press Enter when ready" in the terminal.
  2. 3-second countdown, then records while your hand is visible (same as
     collect_data.py / record_own_clips.py -- drop your hand to end the take).
  3. Shows the captured take for review: press 'r' to redo it, any other
     key to keep it and move to the next take.
  4. After TAKES_PER_WORD good takes, automatically moves to the next word.

Keys during review: r = redo this take | q = quit and save progress | anything else = keep + continue

Run:
    python record_wordlist.py
"""

import logging
import os
import time

import cv2
import numpy as np

import config
from camera import VideoStream, CameraError
from hand_tracker import HandTracker, MODEL_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("signbridge.record_wordlist")

BURST_COUNTDOWN_SEC = 0.75
TAKES_PER_WORD = 15

WORDS = [
    "i", "me", "my", "you", "your", "he", "she", "we", "they", 
    "it", "this", "that", "what", "where", "when", "who", "why", "how",
    "which", "want", "yes", "no", "okay", "please", "thank_you", "sorry",
    "hello", "goodbye", "welcome", "are", "eat", "sleep", "drink", "name", 
    "did", "friends", "professor", "can", "pass "
]


class QuitRequested(Exception):
    pass


def resample_to_seq_len(frames):
    frames = np.stack(frames)
    idxs = np.linspace(0, len(frames) - 1, config.WLASL_SEQ_LEN).astype(int)
    return frames[idxs]


def run_countdown(stream, label, take_num):
    start = time.time()
    while time.time() - start < BURST_COUNTDOWN_SEC:
        ok, frame = stream.read()
        if not ok:
            continue
        remaining = BURST_COUNTDOWN_SEC - (time.time() - start)
        cv2.putText(frame, f"Get ready: {label.upper()}  (take {take_num}/{TAKES_PER_WORD})",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        cv2.putText(frame, f"{remaining:.1f}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 200, 255), 3)
        cv2.imshow("SignBridge - Record Wordlist", frame)
        cv2.waitKey(1)


def record_take(stream, tracker, label, take_num):
    raw_frames = []
    hand_seen = False
    hand_absent_since = None
    last_frame = None

    while True:
        ok, frame = stream.read()
        if not ok:
            continue
        last_frame = frame
        results = tracker.process(frame)
        display = tracker.draw(frame.copy(), results)

        if results.hand_landmarks:
            hand_seen = True
            hand_absent_since = None
            feats = HandTracker.extract_features(results.hand_landmarks[0])
            raw_frames.append(feats)
        elif hand_seen:
            if hand_absent_since is None:
                hand_absent_since = time.time()
            elif time.time() - hand_absent_since >= config.NO_HAND_RESET_SEC:
                break

        cv2.putText(display, f"RECORDING {label.upper()}  take {take_num}/{TAKES_PER_WORD}: {len(raw_frames)} frames",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("SignBridge - Record Wordlist", display)
        cv2.waitKey(1)

    if len(raw_frames) < config.WLASL_MIN_HAND_FRAMES:
        return None, last_frame

    return resample_to_seq_len(raw_frames), last_frame


def review_take(last_frame, label, take_num, frame_count):
    review = last_frame.copy() if last_frame is not None else np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(review, (0, review.shape[0] - 70), (review.shape[1], review.shape[0]), (30, 30, 30), -1)
    cv2.putText(review, f"'{label}' take {take_num}/{TAKES_PER_WORD} captured ({frame_count} frames)",
                (10, review.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 120), 2)
    cv2.putText(review, "r = redo | any other key = keep & continue | q = quit",
                (10, review.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.imshow("SignBridge - Record Wordlist", review)
    key = cv2.waitKey(0) & 0xFF
    if key == ord("q"):
        raise QuitRequested()
    return key == ord("r")


def main():
    if not os.path.exists(MODEL_PATH):
        logger.error("Hand landmark model not found. Run: python setup_model.py")
        return

    X, y = [], []
    if os.path.exists(config.OWN_SEQUENCES_NPZ):
        existing = np.load(config.OWN_SEQUENCES_NPZ, allow_pickle=True)
        X = list(existing["X"])
        y = list(existing["y"])
        logger.info("Loaded %d existing clips -- resuming, already-complete words will be skipped.", len(X))

    try:
        stream = VideoStream().open()
    except CameraError as e:
        logger.error(str(e))
        return

    total_words = len(WORDS)
    quit_early = False

    with HandTracker() as tracker:
        try:
            for word_idx, label in enumerate(WORDS, 1):
                already_done = y.count(label)
                if already_done >= TAKES_PER_WORD:
                    logger.info("[%d/%d] '%s' already has %d/%d takes -- skipping.",
                                word_idx, total_words, label, already_done, TAKES_PER_WORD)
                    continue

                input(f"\n[{word_idx}/{total_words}] Next word: '{label}' "
                      f"({already_done}/{TAKES_PER_WORD} done) -- press Enter when ready...")

                take_num = already_done + 1
                while take_num <= TAKES_PER_WORD:
                    run_countdown(stream, label, take_num)
                    seq, last_frame = record_take(stream, tracker, label, take_num)

                    if seq is None:
                        logger.warning("Take too short -- retrying automatically.")
                        continue

                    try:
                        redo = review_take(last_frame, label, take_num, config.WLASL_SEQ_LEN)
                    except QuitRequested:
                        quit_early = True
                        raise

                    if redo:
                        logger.info("Redoing take %d for '%s'.", take_num, label)
                        continue

                    X.append(seq)
                    y.append(label)
                    logger.info("Saved take %d/%d for '%s'.", take_num, TAKES_PER_WORD, label)
                    take_num += 1

                    # Write to disk after EVERY take -- not just at the end -- so a
                    # crash, force-close, or Ctrl+C never loses more than one take.
                    X_arr = np.stack(X)
                    y_arr = np.array(y)
                    np.savez_compressed(config.OWN_SEQUENCES_NPZ, X=X_arr, y=y_arr)
        except QuitRequested:
            pass
        finally:
            stream.close()
            cv2.destroyAllWindows()

    if X:
        X_arr = np.stack(X)
        y_arr = np.array(y)
        logger.info("Final count: %d total clips across %d words in %s",
                    len(X_arr), len(set(y_arr.tolist())), config.OWN_SEQUENCES_NPZ)

        remaining = [w for w in WORDS if y_arr.tolist().count(w) < TAKES_PER_WORD]
        if remaining:
            logger.info("Words not yet complete (%d takes each needed): %s", TAKES_PER_WORD, remaining)
            logger.info("Run this script again to continue -- it resumes automatically.")
        else:
            logger.info("All %d words fully recorded!", total_words)
            logger.info("Next: python merge_wlasl_datasets.py  (or train directly on just this data)")
    else:
        logger.info("Nothing recorded.")

    if quit_early:
        logger.info("Quit early -- your progress up to this point is saved.")


if __name__ == "__main__":
    main()