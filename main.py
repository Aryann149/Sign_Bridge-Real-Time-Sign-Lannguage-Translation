"""
main.py -- Step 3 checkpoint: live camera feed (DroidCam or laptop webcam)
with real-time hand landmark detection overlaid.

Run this FIRST after setting your phone's IP in config.py, to confirm:
  1. DroidCam is reachable (or the fallback webcam kicks in cleanly).
  2. MediaPipe is detecting your hands reliably.
  3. FPS is high enough for smooth real-time use.

Controls:
  q       - quit
  d       - toggle debug info (FPS, source, landmark count)
  s       - save a snapshot frame to logs/
"""

import logging
import time
import os

import os

import cv2

import config
from camera import VideoStream, CameraError
from hand_tracker import HandTracker, MODEL_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("signbridge.main")


class FPSCounter:
    def __init__(self, smoothing=0.9):
        self.smoothing = smoothing
        self.fps = 0.0
        self._last = time.time()

    def tick(self):
        now = time.time()
        dt = now - self._last
        self._last = now
        if dt > 0:
            instant = 1.0 / dt
            self.fps = self.smoothing * self.fps + (1 - self.smoothing) * instant
        return self.fps


def main():
    if not os.path.exists(MODEL_PATH):
        logger.error(
            "Hand landmark model not found. Run this once first:\n"
            "    python setup_model.py"
        )
        return

    show_debug = True
    fps_counter = FPSCounter()

    try:
        stream = VideoStream().open()
    except CameraError as e:
        logger.error(str(e))
        logger.error(
            "Fix: open the DroidCam app on your phone, note the IP:port it "
            "shows, and update CAMERA_SOURCE in config.py to "
            "'http://<that-ip>:4747/video'. Both devices must be on the "
            "same WiFi network."
        )
        return

    source_label = "Laptop webcam (fallback)" if stream.is_fallback else "DroidCam"

    with HandTracker() as tracker:
        try:
            for frame in stream.frames():
                results = tracker.process(frame)
                frame = tracker.draw(frame, results)

                fps = fps_counter.tick()
                num_hands = len(results.hand_landmarks) if results.hand_landmarks else 0

                if show_debug:
                    cv2.putText(frame, f"Source: {source_label}", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(frame, f"Hands detected: {num_hands}", (10, 75),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    if num_hands == 0:
                        cv2.putText(frame, "No hand detected -- check lighting/framing",
                                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                    (0, 165, 255), 2)

                cv2.imshow("SignBridge - Live Feed (q=quit, d=debug, s=snapshot)", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("d"):
                    show_debug = not show_debug
                elif key == ord("s"):
                    fname = os.path.join(config.LOGS_DIR, f"snapshot_{int(time.time())}.png")
                    cv2.imwrite(fname, frame)
                    logger.info("Saved snapshot: %s", fname)
        finally:
            stream.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
