"""
recognize_own_words_gru.py -- live recognition using the SEPARATE model
trained only on your own recorded clips (record_wordlist.py /
record_own_clips.py / process_own_video_folder.py -> train_word_model.py
--data data/own_sequences.npz).

This model and its vocabulary are completely independent from the WLASL300
model (recognize_words_gru.py) -- different files (config.OWN_MODEL_FILE /
OWN_LABELS_FILE vs config.WLASL_MODEL_FILE / WLASL_LABELS_FILE), so
training or running one never touches the other. Your original 5-word
RandomForest pipeline and the alphabet pipeline also still work exactly as
before via recognize.py and recognize.py --alphabet.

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

Three on-screen buttons sit bottom-right (left to right: reset, undo,
speaker), each clickable, each with a matching keyboard shortcut:
  - Speaker icon / space bar  = speak the current sentence aloud.
  - Undo icon (curved arrow) / u = remove just the last committed word
    (handy when one gesture gets misread instead of nuking the whole
    sentence).
  - Reset icon (trash can) / c   = clear the sentence buffer entirely.

Other keys:
  q      = quit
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

WINDOW_NAME = "SignBridge - Live Recognition (Your Own Words)"

# -- button geometry (bottom-right corner, laid out right-to-left:
#    speaker, then undo, then reset) --
BTN_SIZE = 56
BTN_MARGIN = 16
BTN_GAP = 14


def load_model():
    if not os.path.exists(config.OWN_MODEL_FILE) or not os.path.exists(config.OWN_LABELS_FILE):
        raise FileNotFoundError(
            f"No trained own-words model found at {config.OWN_MODEL_FILE}.\n"
            "Run these first:\n"
            "    python record_wordlist.py   (or record_own_clips.py / process_own_video_folder.py)\n"
            "    python train_word_model.py --data data/own_sequences.npz"
        )
    classes = joblib.load(config.OWN_LABELS_FILE)
    model = SignGRU(hidden_size=config.WLASL_HIDDEN_SIZE, num_classes=len(classes))
    model.load_state_dict(torch.load(config.OWN_MODEL_FILE, map_location="cpu"))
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


def _button_box(frame, slot):
    """Returns (x1, y1, x2, y2) for the button at `slot` positions from the
    right edge (0 = rightmost/speaker, 1 = next one left/undo, ...)."""
    h, w = frame.shape[:2]
    x2 = w - BTN_MARGIN - slot * (BTN_SIZE + BTN_GAP)
    y2 = h - BTN_MARGIN - 50  # sits just above the sentence HUD bar
    x1 = x2 - BTN_SIZE
    y1 = y2 - BTN_SIZE
    return (x1, y1, x2, y2)


def _draw_button_circle(frame, box, hovering, active_color=(80, 160, 80)):
    x1, y1, x2, y2 = box
    bg_color = active_color if hovering else (60, 60, 60)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.circle(frame, (cx, cy), BTN_SIZE // 2, bg_color, -1)
    cv2.circle(frame, (cx, cy), BTN_SIZE // 2, (230, 230, 230), 2)
    return cx, cy


def draw_speaker_button(frame, hovering=False):
    """Draws a simple speaker glyph in the bottom-right corner. Returns the
    button's (x1, y1, x2, y2) bounding box in frame pixel coordinates."""
    box = _button_box(frame, slot=0)
    cx, cy = _draw_button_circle(frame, box, hovering)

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

    return box


def draw_undo_button(frame, hovering=False):
    """Draws a curved-arrow 'undo last word' glyph. Returns its bounding box."""
    box = _button_box(frame, slot=1)
    cx, cy = _draw_button_circle(frame, box, hovering, active_color=(80, 130, 200))

    # curved arrow: arc + arrowhead pointing counter-clockwise (classic undo shape)
    cv2.ellipse(frame, (cx, cy), (13, 13), 0, 40, 300, (255, 255, 255), 2)
    tip = (cx + int(13 * np.cos(np.radians(40))), cy + int(13 * np.sin(np.radians(40))))
    arrow_pts = np.array([
        [tip[0] - 9, tip[1] - 2],
        [tip[0] + 3, tip[1] - 8],
        [tip[0] + 1, tip[1] + 6],
    ], dtype=np.int32)
    cv2.fillPoly(frame, [arrow_pts], (255, 255, 255))

    return box


def draw_reset_button(frame, hovering=False):
    """Draws a small trash-can 'clear sentence' glyph. Returns its bounding box."""
    box = _button_box(frame, slot=2)
    cx, cy = _draw_button_circle(frame, box, hovering, active_color=(200, 90, 90))

    # trash can: lid + body
    cv2.line(frame, (cx - 11, cy - 8), (cx + 11, cy - 8), (255, 255, 255), 2)
    cv2.line(frame, (cx - 4, cy - 12), (cx + 4, cy - 12), (255, 255, 255), 2)
    cv2.rectangle(frame, (cx - 8, cy - 6), (cx + 8, cy + 12), (255, 255, 255), 2)
    cv2.line(frame, (cx - 3, cy - 2), (cx - 3, cy + 8), (255, 255, 255), 1)
    cv2.line(frame, (cx + 3, cy - 2), (cx + 3, cy + 8), (255, 255, 255), 1)

    return box


class MouseState:
    """Small mutable holder so the cv2 mouse callback can read/write shared
    state for all three buttons (speaker, undo, reset)."""
    def __init__(self):
        self.speaker_box = (0, 0, 0, 0)
        self.undo_box = (0, 0, 0, 0)
        self.reset_box = (0, 0, 0, 0)
        self.speaker_hover = False
        self.undo_hover = False
        self.reset_hover = False
        self.speaker_clicked = False
        self.undo_clicked = False
        self.reset_clicked = False


def _inside(box, x, y):
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2


def make_mouse_callback(state):
    def _on_mouse(event, x, y, flags, userdata):
        state.speaker_hover = _inside(state.speaker_box, x, y)
        state.undo_hover = _inside(state.undo_box, x, y)
        state.reset_hover = _inside(state.reset_box, x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            if state.speaker_hover:
                state.speaker_clicked = True
            elif state.undo_hover:
                state.undo_clicked = True
            elif state.reset_hover:
                state.reset_clicked = True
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

                # -- buttons (drawn first so we know their boxes for this frame) --
                mouse_state.speaker_box = draw_speaker_button(frame, hovering=mouse_state.speaker_hover)
                mouse_state.undo_box = draw_undo_button(frame, hovering=mouse_state.undo_hover)
                mouse_state.reset_box = draw_reset_button(frame, hovering=mouse_state.reset_hover)

                if mouse_state.speaker_clicked:
                    if sentence:
                        speak_async(" ".join(sentence))
                        logger.info("Speaker button clicked -- speaking: %s", " ".join(sentence))
                    mouse_state.speaker_clicked = False

                if mouse_state.undo_clicked:
                    if sentence:
                        removed = sentence.pop()
                        last_prediction_text = f"(undid: {removed})"
                        logger.info("Undo button clicked -- removed last word: %s", removed)
                    mouse_state.undo_clicked = False

                if mouse_state.reset_clicked:
                    sentence.clear()
                    current_gesture = []
                    last_prediction_text = ""
                    logger.info("Reset button clicked -- sentence cleared.")
                    mouse_state.reset_clicked = False

                # -- HUD: sentence bar --
                sentence_text = " ".join(sentence) if sentence else "(sign something...)"
                cv2.rectangle(frame, (0, frame.shape[0] - 50), (frame.shape[1], frame.shape[0]), (30, 30, 30), -1)
                cv2.putText(frame, sentence_text, (10, frame.shape[0] - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2)

                if show_debug:
                    cv2.putText(frame, f"Buffer: {len(current_gesture)} frames | Last: {last_prediction_text}",
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                    cv2.putText(frame, "click speaker/undo/reset or space=speak  u=undo  c=clear  q=quit",
                                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                cv2.imshow(WINDOW_NAME, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("c"):
                    sentence.clear()
                    current_gesture = []
                    last_prediction_text = ""
                elif key == ord("u"):
                    if sentence:
                        removed = sentence.pop()
                        last_prediction_text = f"(undid: {removed})"
                        logger.info("Undo key pressed -- removed last word: %s", removed)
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