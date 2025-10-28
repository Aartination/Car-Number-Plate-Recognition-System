import cv2
import time

name_map = {
    'dshow': cv2.CAP_DSHOW,
    'msmf': cv2.CAP_MSMF,
    'any': cv2.CAP_ANY,
}

indices = list(range(0, 6))
backends = ['dshow', 'msmf', 'any']

print('Probing camera indices 0..5 with backends dshow, msmf, any')
results = []
for i in indices:
    for b in backends:
        flag = name_map.get(b, cv2.CAP_ANY)
        cap = cv2.VideoCapture(i, flag)
        ok = cap.isOpened()
        frame_ok = False
        if ok:
            # try to read one frame
            ret, frame = cap.read()
            if ret and frame is not None:
                frame_ok = True
        print(f'Index {i} backend {b}: opened={ok}, frame={frame_ok}')
        results.append((i, b, ok, frame_ok))
        try:
            cap.release()
        except Exception:
            pass
        time.sleep(0.3)

print('\nSummary:')
for i, b, ok, frame_ok in results:
    if ok and frame_ok:
        print(f'  -> Index {i} works with backend {b}')

print('\nProbe complete')
