import cv2, time

cap = cv2.VideoCapture(1, cv2.CAP_MSMF)
print('isOpened:', cap.isOpened())

fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
fourcc_str = ''.join(chr((fourcc >> (8*i)) & 0xFF) for i in range(4)) if fourcc > 0 else 'unknown'
print('native fourcc:', fourcc_str, 'raw:', fourcc)
print('native res:', int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 'x', int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

time.sleep(1.0)

for i in range(8):
    ok, f = cap.read()
    if f is not None:
        b, g, r = f[:, :, 0].mean(), f[:, :, 1].mean(), f[:, :, 2].mean()
        print(i, 'shape=' + str(f.shape), 'B=' + str(round(b,1)), 'G=' + str(round(g,1)), 'R=' + str(round(r,1)))
    else:
        print(i, 'None, ok=' + str(ok))
    time.sleep(0.2)

cap.release()
