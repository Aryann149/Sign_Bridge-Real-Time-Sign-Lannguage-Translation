import cv2, time

cap = cv2.VideoCapture(1, cv2.CAP_MSMF)
print("isOpened:", cap.isOpened())
print("default res:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

# Deliberately NOT setting width/height/fourcc -- just read whatever
# the device wants to give us by default.
time.sleep(1.0)

for i in range(10):
    ok, f = cap.read()
    if f is not None:
        b, g, r = f[:, :, 0].mean(), f[:, :, 1].mean(), f[:, :, 2].mean()
        print(i, "shape=" + str(f.shape), "B=" + str(round(b,1)), "G=" + str(round(g,1)), "R=" + str(round(r,1)))
    else:
        print(i, "None, ok=" + str(ok))
    time.sleep(0.3)

cv2.imwrite("no_props_snapshot.png", f if f is not None else 0)
cap.release()
