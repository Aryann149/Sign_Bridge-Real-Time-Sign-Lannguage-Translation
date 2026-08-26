import cv2, time
for fourcc_str in ['YUY2', 'NV12', 'I420', 'BGR3', 'RGB3', '']:
    cap = cv2.VideoCapture(1, cv2.CAP_MSMF)
    if fourcc_str:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_str))
    time.sleep(0.5)
    ok, f = cap.read()
    ok, f = cap.read()
    ok, f = cap.read()
    if f is not None:
        b,g,r = f[:,:,0].mean(), f[:,:,1].mean(), f[:,:,2].mean()
        actual = int(cap.get(cv2.CAP_PROP_FOURCC))
        actual_str = chr(actual&0xFF)+chr((actual>>8)&0xFF)+chr((actual>>16)&0xFF)+chr((actual>>24)&0xFF)
        print(fourcc_str or 'default', '->', 'actual=' + actual_str, 'B=' + str(round(b,1)), 'G=' + str(round(g,1)), 'R=' + str(round(r,1)))
    else:
        print(fourcc_str or 'default', '-> None')
    cap.release()
    time.sleep(0.3)
