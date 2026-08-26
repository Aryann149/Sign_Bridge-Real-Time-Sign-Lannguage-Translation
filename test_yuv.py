import cv2, time
import numpy as np
cap = cv2.VideoCapture(1, cv2.CAP_MSMF)
time.sleep(3.0)
ok, f = cap.read()
ok, f = cap.read()
ok, f = cap.read()
print('Shape:', f.shape, 'dtype:', f.dtype)

# Try treating it as YUY2 (YUYV) packed format
# YUY2: each 4 bytes = 2 pixels: Y0 U Y1 V
h, w = f.shape[:2]
print('height:', h, 'width:', w)

# Try cvtColor conversions
for code_name, code in [('YUV2BGR_YUY2', cv2.COLOR_YUV2BGR_YUY2),
                         ('YUV2BGR_UYVY', cv2.COLOR_YUV2BGR_UYVY),
                         ('YUV2BGR_Y422', cv2.COLOR_YUV2BGR_Y422)]:
    try:
        converted = cv2.cvtColor(f, code)
        b,g,r = converted[:,:,0].mean(), converted[:,:,1].mean(), converted[:,:,2].mean()
        print(code_name, '-> B=' + str(round(b,1)), 'G=' + str(round(g,1)), 'R=' + str(round(r,1)))
    except Exception as e:
        print(code_name, '-> ERROR:', e)
cap.release()
