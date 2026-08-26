"""
SignBridge central config.
Edit CAMERA_SOURCE here once DroidCam is running on your phone -- nothing
else in the codebase should need to change.
"""

import os

# ---------------------------------------------------------------------------
# CAMERA
# ---------------------------------------------------------------------------
# DroidCam (WiFi) exposes an MJPEG stream at this URL once the app is running
# on your phone and both devices are on the same WiFi network:
#   http://<phone-ip>:4747/video
#
# DroidCam (USB, via DroidCam Client on Windows) instead creates a virtual
# webcam device -- in that case set CAMERA_SOURCE to an integer index
# (0, 1, 2 ...) instead of a URL string. Run tools/list_cameras.py to find it.
#
# Leave as None to auto-fallback to the laptop's built-in webcam (index 0).
CAMERA_SOURCE = 1  # <-- CHANGE THIS to your phone's IP
FALLBACK_CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
TARGET_FPS = 30

# ---------------------------------------------------------------------------
# MEDIAPIPE HANDS
# ---------------------------------------------------------------------------
MAX_NUM_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.5

# ---------------------------------------------------------------------------
# PREDICTION STABILITY
# ---------------------------------------------------------------------------
STABILITY_WINDOW = 12          # how many recent frames to look at
STABILITY_MIN_AGREEMENT = 0.75  # fraction of window that must agree to "commit" a sign
NO_HAND_RESET_SEC = 1.0         # hand must disappear/change this long before the next word can commit

# ---------------------------------------------------------------------------
# DATASET COLLECTION
# ---------------------------------------------------------------------------
SAMPLES_PER_BURST = 60     # frames captured per countdown-triggered burst
BURST_COUNTDOWN_SEC = 3    # seconds of countdown before capture starts

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

for _d in (DATA_DIR, MODELS_DIR, LOGS_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# VOCAB (ASL only -- extend this list as you collect more signs)
# ---------------------------------------------------------------------------
VOCAB = ["hello", "thanks", "yes", "no", "please"]

# Keyboard shortcut -> sign, used by collect_data.py during recording
VOCAB_KEYS = {
    "1": "hello",
    "2": "thanks",
    "3": "yes",
    "4": "no",
    "5": "please",
}

DATASET_CSV = os.path.join(DATA_DIR, "asl_dataset.csv")
MODEL_FILE = os.path.join(MODELS_DIR, "asl_classifier.joblib")
LABELS_FILE = os.path.join(MODELS_DIR, "asl_labels.joblib")

# ---------------------------------------------------------------------------
# ASL ALPHABET (fingerspelling bonus feature, from the Kaggle asl-alphabet
# image dataset -- processed into landmarks so it plugs into the same
# RandomForest pipeline as the word signs above)
# ---------------------------------------------------------------------------
# Point this at wherever you extracted the dataset. Expected structure:
#   <ALPHABET_DATASET_DIR>/<letter>/*.jpg   e.g. .../A/A1.jpg, .../B/B1.jpg
ALPHABET_DATASET_DIR = r"C:\Users\asus\Downloads\archive (1)\asl_alphabet_train\asl_alphabet_train"

# Images to sample per letter folder. The dataset has ~3000/class, but
# landmark features need far less data than raw-pixel CNNs -- start small,
# only raise this if accuracy disappoints.
ALPHABET_SAMPLES_PER_CLASS = 400

ALPHABET_CSV = os.path.join(DATA_DIR, "asl_alphabet_landmarks.csv")
ALPHABET_MODEL_FILE = os.path.join(MODELS_DIR, "asl_alphabet_classifier.joblib")
ALPHABET_LABELS_FILE = os.path.join(MODELS_DIR, "asl_alphabet_labels.joblib")

# ---------------------------------------------------------------------------
# WLASL WORD-LEVEL DATASET (multi-word expansion, separate from the original
# 5-word RandomForest pipeline above -- this trains a sequence model (GRU)
# instead, since these are dynamic/motion signs, not static poses).
#
# Dataset: https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed
# Download WLASL_v0.3.json from that dataset and drop it at WLASL_JSON_PATH
# before running wlasl_filter_glosses.py.
# ---------------------------------------------------------------------------
KAGGLE_DATASET_SLUG = "risangbaskoro/wlasl-processed"

# This dataset stores its splits as nslt_<N>.json files: each entry maps a
# video_id to {"subset": ..., "action": [class_id, start_frame, end_frame]}.
# class_id is a NUMBER, not a word -- wlasl_class_list.txt (id<TAB>gloss,
# one per line, 2000 total) is what turns it into an actual word.
# Since we're using the 300-word split, point WLASL_SPLIT_JSON_PATH at
# nslt_300.json specifically (not WLASL_v0.3.json).
WLASL_SPLIT_JSON_PATH = r"C:\Users\asus\Downloads\archive (2)\nslt_300.json"
WLASL_CLASS_LIST_PATH = r"C:\Users\asus\Downloads\archive (2)\wlasl_class_list.txt"
WLASL_VIDEOS_DIR = r"C:\Users\asus\Downloads\archive (2)\videos"

WLASL_NUM_CLASSES = 300           # WLASL300 -- change to 100 / 1000 / 2000 if you want a different scope
WLASL_SELECTED_JSON = os.path.join(DATA_DIR, "wlasl_selected.json")
WLASL_SEQUENCES_NPZ = os.path.join(DATA_DIR, "wlasl_sequences.npz")
OWN_SEQUENCES_NPZ = os.path.join(DATA_DIR, "own_sequences.npz")
# Point this at your own_dataset/ folder: own_dataset/<label>/<video files>
OWN_VIDEO_FOLDER_DIR = os.path.join(DATA_DIR, "own_dataset")
WLASL_COMBINED_SEQUENCES_NPZ = os.path.join(DATA_DIR, "wlasl_sequences_combined.npz")

WLASL_SEQ_LEN = 40                # every clip is resampled to exactly this many frames
WLASL_MIN_HAND_FRAMES = 10        # skip a clip if a hand was detected in fewer frames than this

WLASL_MODEL_FILE = os.path.join(MODELS_DIR, "wlasl_gru_classifier.pt")
WLASL_LABELS_FILE = os.path.join(MODELS_DIR, "wlasl_labels.joblib")

# Separate model trained ONLY on your own recorded words -- kept completely
# distinct from the WLASL300 model above so training one never overwrites
# the other, regardless of which --data was used.
OWN_MODEL_FILE = os.path.join(MODELS_DIR, "own_gru_classifier.pt")
OWN_LABELS_FILE = os.path.join(MODELS_DIR, "own_labels.joblib")

WLASL_HIDDEN_SIZE = 128
WLASL_NUM_EPOCHS = 40
WLASL_BATCH_SIZE = 32
WLASL_LEARNING_RATE = 1e-3
WLASL_MIN_GESTURE_FRAMES = 8       # ignore gestures shorter than this (accidental hand flicker)
WLASL_CONFIDENCE_THRESHOLD = 0.5   # minimum softmax confidence to commit a predicted word