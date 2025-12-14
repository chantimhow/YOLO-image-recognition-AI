import os

os.environ["QT_QPA_PLATFORM"] = "xcb"


# ... rest of your code
import cv2 as cv
from ultralytics import YOLO

model = YOLO("best.pt")

webcam = cv.VideoCapture(0)
success = True
while success:
    success, frame = webcam.read()
    if not success:
        print("cannot capture webcam!")
    result = model.predict(frame)
    cv.imshow("ai predict", result[0].plot())
    if cv.waitKey(60) & 0xFF == ord("q"):
        break
frame.release()
cv.destroyAllWindows()
