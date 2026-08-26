"""
tools/list_cameras.py

Run this to find which camera index DroidCam registered as when connected
via USB (or to see all cameras Windows currently recognizes).

Usage:
    python tools/list_cameras.py
"""

import cv2

def list_cameras(max_index=8):
    print("Scanning camera indices 0..%d ..." % (max_index - 1))
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                print(f"  [{i}] AVAILABLE  -- resolution {w}x{h}")
                found.append(i)
            else:
                print(f"  [{i}] opened but no frame (skip)")
            cap.release()
        else:
            print(f"  [{i}] not available")
    if not found:
        print("\nNo cameras found. Is DroidCam Client running and connected?")
    else:
        print(f"\nFound {len(found)} camera(s): {found}")
        print("Set CAMERA_SOURCE in config.py to the index that shows your phone's feed.")

if __name__ == "__main__":
    list_cameras()
