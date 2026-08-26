"""
recognize_words_gru.py -- live recognition using the WLASL GRU word model.

This is a SEPARATE script from recognize.py -- your original 5-word
RandomForest pipeline and the alphabet pipeline both still work exactly as
before via recognize.py and recognize.py --alphabet. This script handles
the larger WLASL vocabulary using a sequence model instead of a per-frame
classifier.

How word storage works:
  1. While a hand is visible, every frame's landmark vector is appended to
     a "current gesture" buffer.
  2. When the hand disappears (drop your hand between words -- same pause
     idea as recognize.py), the buffered gesture is resampled to
     WLASL_SEQ_LEN frames (same as training) and run through the GRU.
  3. If the model's confidence clears WLASL_CONFIDENCE_THRESHOLD, the
     predicted word is appended to the `sentence` list and shown in the
     HUD bar at the bottom of the frame -- so signing "how", pausing,
     "are", pausing, "you" builds up "how are you" left to right.

Speaking the sentence -- two ways, either works:
  - Click the speaker icon drawn in the bottom-right corner of the window.
  - Press the space bar.
Both call the same speak_async() function.

Other keys:
  q      = quit
  c      = clear the sentence buffer
  d      = toggle debug overlay
"""

import logging
import os
import threading
import time

import cv2
import joblib
import numpy as np
import torch

import config
from camera import VideoStream, CameraError
from hand_tracker import HandTracker, MODEL_PATH
from train_word_model import SignGRU

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("signbridge.recognize_words_gru")

WINDOW_NAME = "SignBridge - Live Recognition (WLASL words)"

# -- speaker button geometry (bottom-right corner) --
BTN_SIZE = 56
BTN_MARGIN = 16


def load_model():
    if not os.path.exists(config.WLASL_MODEL_FILE) or not os.path.exists(config.WLASL_LABELS_FILE):
        raise FileNotFoundError(
            f"No trained WLASL model found at {config.WLASL_MODEL_FILE}.\n"
            "Run these first:\n"
            "    python wlasl_filter_glosses.py\n"
            "    python wlasl_extract_sequences.py\n"
            "    python train_word_model.py"
        )
    classes = joblib.load(config.WLASL_LABELS_FILE)
    model = SignGRU(hidden_size=config.WLASL_HIDDEN_SIZE, num_classes=len(classes))
    model.load_state_dict(torch.load(config.WLASL_MODEL_FILE, map_location="cpu"))
    model.eval()
    return model, classes


def resample_to_seq_len(frames):
    """frames: list of (63,) arrays of any length -> (WLASL_SEQ_LEN, 63)"""
    frames = np.stack(frames)
    idxs = np.linspace(0, len(frames) - 1, config.WLASL_SEQ_LEN).astype(int)
    return frames[idxs]


def classify_gesture(model, classes, frames):
    seq = resample_to_seq_len(frames)
    x = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)  # (1, seq_len, 63)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        best_idx = int(probs.argmax())
        confidence = float(probs[best_idx])
    return classes[best_idx], confidence


def speak_async(text):
    from voice_avatar import speak_with_avatar

    def _run():
        speak_with_avatar(text, window_name="SignBridge Avatar")

    threading.Thread(target=_run, daemon=True).start()


def draw_speaker_button(frame, hovering=False):
    """Draws a simple speaker glyph in the bottom-right corner. Returns the
    button's (x1, y1, x2, y2) bounding box in frame pixel coordinates."""
    h, w = frame.shape[:2]
    x2 = w - BTN_MARGIN
    y2 = h - BTN_MARGIN - 50  # sits just above the sentence HUD bar
    x1 = x2 - BTN_SIZE
    y1 = y2 - BTN_SIZE

    bg_color = (80, 160, 80) if hovering else (60, 60, 60)
    cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), BTN_SIZE // 2, bg_color, -1)
    cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), BTN_SIZE // 2, (230, 230, 230), 2)

    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    # speaker body (small rectangle + triangle, classic speaker-icon shape)
    box_pts = np.array([
        [cx - 14, cy - 6], [cx - 14, cy + 6], [cx - 6, cy + 6], [cx - 6, cy - 6]
    ], dtype=np.int32)
    tri_pts = np.array([
        [cx - 6, cy - 6], [cx - 6, cy + 6], [cx + 8, cy + 14], [cx + 8, cy - 14]
    ], dtype=np.int32)
    cv2.fillPoly(frame, [box_pts], (255, 255, 255))
    cv2.fillPoly(frame, [tri_pts], (255, 255, 255))
    # sound arcs
    cv2.ellipse(frame, (cx + 12, cy), (6, 10), 0, -50, 50, (255, 255, 255), 2)
    cv2.ellipse(frame, (cx + 17, cy), (10, 15), 0, -50, 50, (255, 255, 255), 2)

    return (x1, y1, x2, y2)


class MouseState:
    """Small mutable holder so the cv2 mouse callback can read/write shared state."""
    def __init__(self):
        self.button_box = (0, 0, 0, 0)
        self.hovering = False
        self.clicked = False


def make_mouse_callback(state):
    def _on_mouse(event, x, y, flags, userdata):
        x1, y1, x2, y2 = state.button_box
        inside = x1 <= x <= x2 and y1 <= y <= y2
        state.hovering = inside
        if event == cv2.EVENT_LBUTTONDOWN and inside:
            state.clicked = True
    return _on_mouse


def main():
    if not os.path.exists(MODEL_PATH):
        logger.error("Hand landmark model not found. Run: python setup_model.py")
        return

    try:
        model, classes = load_model()
    except FileNotFoundError as e:
        logger.error(str(e))
        return

    try:
        stream = VideoStream().open()
    except CameraError as e:
        logger.error(str(e))
        return

    sentence = []
    current_gesture = []
    hand_absent_since = None
    last_prediction_text = ""
    show_debug = True

    mouse_state = MouseState()
    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, make_mouse_callback(mouse_state))

    with HandTracker() as tracker:
        try:
            for frame in stream.frames():
                results = tracker.process(frame)
                frame = tracker.draw(frame, results)

                if results.hand_landmarks:
                    hand_absent_since = None
                    feats = HandTracker.extract_features(results.hand_landmarks[0])
                    current_gesture.append(feats)
                else:
                    if hand_absent_since is None:
                        hand_absent_since = time.time()

                    hand_has_reset = time.time() - hand_absent_since >= config.NO_HAND_RESET_SEC
                    if hand_has_reset and len(current_gesture) >= config.WLASL_MIN_GESTURE_FRAMES:
                        word, confidence = classify_gesture(model, classes, current_gesture)
                        if confidence >= config.WLASL_CONFIDENCE_THRESHOLD:
                            sentence.append(word)
                            last_prediction_text = f"{word} ({confidence:.2f})"
                            logger.info("Committed: %s (confidence %.0f%%)", word, confidence * 100)
                        else:
                            last_prediction_text = f"(unsure: {word} {confidence:.2f})"
                        current_gesture = []
                    elif hand_has_reset:
                        current_gesture = []  # too short, discard as noise

                # -- speaker button (drawn first so we know its box for this frame) --
                mouse_state.button_box = draw_speaker_button(frame, hovering=mouse_state.hovering)
                if mouse_state.clicked:
                    if sentence:
                        speak_async(" ".join(sentence))
                        logger.info("Speaker button clicked -- speaking: %s", " ".join(sentence))
                    mouse_state.clicked = False

                # -- HUD: sentence bar --
                sentence_text = " ".join(sentence) if sentence else "(sign something...)"
                cv2.rectangle(frame, (0, frame.shape[0] - 50), (frame.shape[1], frame.shape[0]), (30, 30, 30), -1)
                cv2.putText(frame, sentence_text, (10, frame.shape[0] - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2)

                if show_debug:
                    cv2.putText(frame, f"Buffer: {len(current_gesture)} frames | Last: {last_prediction_text}",
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                    cv2.putText(frame, "click speaker or space=speak  c=clear  q=quit",
                                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                cv2.imshow(WINDOW_NAME, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("c"):
                    sentence.clear()
                    current_gesture = []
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