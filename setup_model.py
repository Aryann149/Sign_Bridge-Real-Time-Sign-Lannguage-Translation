"""
setup_model.py -- one-time download of the MediaPipe hand landmark model
file used by the new Tasks API in hand_tracker.py.

Run this once, before running main.py for the first time:
    python setup_model.py

If your machine has no internet access, download the file manually from the
URL below on any machine and drop it at: models/hand_landmarker.task
"""

import os
import urllib.request

import config

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join(config.MODELS_DIR, "hand_landmarker.task")


def main():
    if os.path.exists(MODEL_PATH):
        size_kb = os.path.getsize(MODEL_PATH) / 1024
        print(f"Model already present at {MODEL_PATH} ({size_kb:.0f} KB) -- nothing to do.")
        return

    print(f"Downloading hand landmark model from:\n  {MODEL_URL}")
    print(f"Saving to:\n  {MODEL_PATH}\n")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        pct = min(downloaded / total_size * 100, 100) if total_size > 0 else 0
        print(f"\r  {pct:5.1f}%", end="", flush=True)

    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=_progress)
        print("\nDone. You can now run: python main.py")
    except Exception as e:
        print(f"\nDownload failed: {e}")
        print(
            "If you're behind a firewall/VPN blocking this, download the "
            f"file manually from the URL above on any device and copy it to:\n"
            f"  {MODEL_PATH}"
        )


if __name__ == "__main__":
    main()
