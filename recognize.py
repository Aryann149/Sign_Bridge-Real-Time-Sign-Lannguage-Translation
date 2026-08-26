"""
recognize.py -- the full live pipeline: camera + landmarks + trained
classifier + stability smoothing + sentence buffer + avatar speech.

How word-by-word sentence building works:
  1. Every frame, the classifier predicts a sign from the current hand pose.
  2. We keep the last STABILITY_WINDOW predictions in a rolling buffer.
  3. A sign "commits" (gets added to the sentence) once it makes up at
     least STABILITY_MIN_AGREEMENT of that window -- this stops single
     flickery frames from committing garbage.
  4. After a sign commits, your hand must disappear or change pose for
     NO_HAND_RESET_SEC before the NEXT sign is allowed to commit -- this is
     what makes "sign word, pause, sign word" work instead of the same
     sign committing 40 times while you hold it.

Keys:
  q      = quit
  space  = speak the current sentence aloud (via the avatar)
  c      = clear the sentence buffer
  d      = toggle debug overlay
"""

import argparse
import collections
import logging
import os
import threading
import time

import cv2
import joblib

import config
from camera import VideoStream, CameraError
from hand_tracker import HandTracker, MODEL_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("signbridge.recognize")


def load_model(alphabet=False):
    model_file = config.ALPHABET_MODEL_FILE if alphabet else config.MODEL_FILE
    labels_file = config.ALPHABET_LABELS_FILE if alphabet else config.LABELS_FILE
    train_cmd = "python train_model.py --alphabet" if alphabet else "python train_model.py"
    collect_cmd = "python preprocess_asl_alphabet.py" if alphabet else "python collect_data.py"

    if not os.path.exists(model_file):
        raise FileNotFoundError(
            f"No trained model found at {model_file}.\n"
            "Run these first:\n"
            f"    {collect_cmd}\n"
            f"    {train_cmd}"
        )
    clf = joblib.load(model_file)
    labels = joblib.load(labels_file)
    return clf, labels


def speak_async(text):
    """Runs the avatar in a background thread so the camera loop doesn't freeze."""
    from voice_avatar import speak_with_avatar

    def _run():
        speak_with_avatar(text, window_name="SignBridge Avatar")

    threading.Thread(target=_run, daemon=True).start()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--alphabet", action="store_true",
        help="Recognize ASL alphabet letters instead of word signs."
    )
    args = parser.parse_args()

    if not os.path.exists(MODEL_PATH):
        logger.error("Hand landmark model not found. Run: python setup_model.py")
        return

    try:
        clf, labels = load_model(alphabet=args.alphabet)
    except FileNotFoundError as e:
        logger.error(str(e))
        return

    try:
        stream = VideoStream().open()
    except CameraError as e:
        logger.error(str(e))
        return

    recent_predictions = collections.deque(maxlen=config.STABILITY_WINDOW)
    sentence = []
    last_committed_sign = None
    hand_absent_since = None
    show_debug = True

    with HandTracker() as tracker:
        try:
            for frame in stream.frames():
                results = tracker.process(frame)
                frame = tracker.draw(frame, results)

                current_sign = None
                confidence = 0.0

                if results.hand_landmarks:
                    hand_absent_since = None
                    feats = HandTracker.extract_features(results.hand_landmarks[0])
                    probs = clf.predict_proba([feats])[0]
                    best_idx = probs.argmax()
                    current_sign = clf.classes_[best_idx]
                    confidence = probs[best_idx]
                    recent_predictions.append(current_sign)
                else:
                    if hand_absent_since is None:
                        hand_absent_since = time.time()
                    recent_predictions.clear()

                # -- stability check: does one sign dominate the recent window? --
                if len(recent_predictions) == config.STABILITY_WINDOW:
                    most_common, count = collections.Counter(recent_predictions).most_common(1)[0]
                    agreement = count / config.STABILITY_WINDOW

                    hand_has_reset = (
                        hand_absent_since is not None
                        and time.time() - hand_absent_since >= config.NO_HAND_RESET_SEC
                    )
                    can_commit = (
                        agreement >= config.STABILITY_MIN_AGREEMENT
                        and (most_common != last_committed_sign or last_committed_sign is None)
                    )

                    if can_commit:
                        sentence.append(most_common)
                        last_committed_sign = most_common
                        logger.info("Committed: %s (agreement %.0f%%)", most_common, agreement * 100)
                        recent_predictions.clear()

                # a brief hand-drop resets so the SAME sign can be signed twice in a row
                if hand_absent_since is not None and time.time() - hand_absent_since >= config.NO_HAND_RESET_SEC:
                    last_committed_sign = None

                # -- HUD --
                sentence_text = " ".join(sentence) if sentence else "(sign something...)"
                cv2.rectangle(frame, (0, frame.shape[0] - 50), (frame.shape[1], frame.shape[0]), (30, 30, 30), -1)
                cv2.putText(frame, sentence_text, (10, frame.shape[0] - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2)

                if show_debug:
                    cv2.putText(frame, f"Current: {current_sign or '-'} ({confidence:.2f})",
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(frame, "space=speak  c=clear  q=quit",
                                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                cv2.imshow(
                    "SignBridge - Live Recognition (Alphabet)" if args.alphabet
                    else "SignBridge - Live Recognition",
                    frame,
                )

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("c"):
                    sentence.clear()
                    last_committed_sign = None
                elif key == ord("d"):
                    show_debug = not show_debug
                elif key == ord(" "):
                    if sentence:
                        speak_async(" ".join(sentence))
        finally:
            stream.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
