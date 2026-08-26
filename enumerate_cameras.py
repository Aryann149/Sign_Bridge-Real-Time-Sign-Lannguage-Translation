"""
Opens camera indices 0-4 with MSMF, grabs a frame from each, prints
basic stats, and saves a snapshot .png for each so you can SEE which
index is your laptop webcam, which is DroidCam, and which are empty/
placeholder slots. Run this once, look at the saved images, and
whichever one shows your actual DroidCam feed (matching what DroidCam
Client shows) -- note that index number.
"""
import cv2
import time

for idx in range(5):
    print(f"\n--- index {idx} ---")
    cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
    if not cap.isOpened():
        print("  could not open")
        cap.release()
        continue

    time.sleep(0.7)  # let it warm up

    frame = None
    for _ in range(10):
        ok, f = cap.read()
        if ok and f is not None and f.size > 0:
            frame = f
        time.sleep(0.1)

    if frame is None:
        print("  opened but never returned a frame")
    else:
        b, g, r = frame[:, :, 0].mean(), frame[:, :, 1].mean(), frame[:, :, 2].mean()
        print(f"  shape={frame.shape}  B={b:.1f} G={g:.1f} R={r:.1f}")
        fname = f"camera_index_{idx}.png"
        cv2.imwrite(fname, frame)
        print(f"  saved snapshot: {fname}")

    cap.release()

print("\nDone. Open the saved camera_index_N.png files and check which one is your DroidCam feed.")
