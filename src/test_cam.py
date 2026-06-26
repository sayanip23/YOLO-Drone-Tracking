import cv2
import os

# Use TCP instead of UDP
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

url = "rtsp://192.168.8.25:8554/main.264"

# Open stream
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

# Reduce internal buffer
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Could not open stream")
    exit()

while True:

    # Throw away old frames
    for _ in range(2):
        cap.grab()

    # Get newest frame
    ret, frame = cap.retrieve()

    if not ret:
        print("Frame not received")
        continue

    # Resize to reduce CPU load
    frame = cv2.resize(frame, (960, 540))

    cv2.imshow("RTSP", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()