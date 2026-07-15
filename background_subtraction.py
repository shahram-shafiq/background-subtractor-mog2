import numpy as np
import cv2

video_path = "video.mp4"
cam = cv2.VideoCapture(video_path)

# mog2 builds a background model over time instead of just comparing 2 frames
back_sub = cv2.createBackgroundSubtractorMOG2()

# so the video plays at normal speed no matter what footage we use
video_fps = cam.get(cv2.CAP_PROP_FPS)
wait_time = int(1000 / video_fps) if video_fps > 0 else 30

min_area = 500
kernel = np.ones((3, 3), np.uint8)

# shrinking the windows so the video actually fits on screen
cv2.namedWindow("original video", cv2.WINDOW_NORMAL)
cv2.resizeWindow("original video", 800, 450)
cv2.moveWindow("original video", 0, 100)

# putting this one to the right of the normal footage instead of stacked on top
cv2.namedWindow("what mog2 thinks is moving", cv2.WINDOW_NORMAL)
cv2.resizeWindow("what mog2 thinks is moving", 800, 450)
cv2.moveWindow("what mog2 thinks is moving", 820, 100)

while True:
    ok, frame = cam.read()
    if not ok:
        break

    fg_mask = back_sub.apply(frame)

    # mog2 marks shadows as gray, this keeps only solid white (real movement)
    clean_mask = cv2.threshold(fg_mask, 254, 255, cv2.THRESH_BINARY)[1]
    # wipes out small noise specks but keeps the real blobs
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, kernel)

    contours = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]

    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("original video", frame)
    cv2.imshow("what mog2 thinks is moving", clean_mask)

    if cv2.waitKey(wait_time) & 0xFF == 27:
        break

cam.release()
cv2.destroyAllWindows()
