import cv2, time
import numpy as np
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
time.sleep(1.0)
for i in range(5):
    ok, f = cap.read()
    if f is not None:
        b,g,r = f[:,:,0].mean(), f[:,:,1].mean(), f[:,:,2].mean()
        print(i, 'B=' + str(round(b,1)), 'G=' + str(round(g,1)), 'R=' + str(round(r,1)))
    else:
        print(i, 'None')
cap.release()
