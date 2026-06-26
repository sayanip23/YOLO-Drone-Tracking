
from ultralytics import YOLO
import cv2
from crop_feature import target_crop
import os
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# -------------------
# Load model
# -------------------
model = YOLO("yolov8n.pt")

# -------------------
# Open video
# -------------------

url = "rtsp://192.168.8.25:8554/main.264"
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
if not cap.isOpened():
    print("Could not open stream")
    exit()
# # -------------------
# Globals
# -------------------
current_objects = []
selected_id = None

tracked_box = None
frame_count = 0
last_results = None
# -------------------
# Mouse click callback
# -------------------
def mouse_callback(event, x, y, flags, param):

    global selected_id

    if event == cv2.EVENT_LBUTTONDOWN:

        best_dist = float("inf")
        best_id = None

        for obj in current_objects:

            x1, y1, x2, y2 = obj["box"]

            margin = 30

            if (x1 - margin <= x <= x2 + margin and
                y1 - margin <= y <= y2 + margin):

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                dist = (cx - x) ** 2 + (cy - y) ** 2

                if dist < best_dist:
                    best_dist = dist
                    best_id = obj["id"]

        if best_id is not None:

            selected_id = best_id

            print("Selected ID:", selected_id)


# -------------------
# Window
# -------------------
cv2.namedWindow("Tracking")
cv2.setMouseCallback("Tracking", mouse_callback)


# -------------------
# Main loop
# -------------------
while True:

    # ret, frame = cap.read()

    # if not ret:
    #     break

    # Throw away old frames
    for _ in range(2):
        cap.grab()

# Get newest frame
    ret, frame = cap.retrieve()

    if not ret:
        print("Frame not received")
        continue

# Resize to reduce CPU load
    frame = cv2.resize(frame,(960,540))
    frame_count += 1

    # # -------------------
    # # Run YOLO only every N frames
    # # -------------------
    # if frame_count % DETECT_INTERVAL == 0 or last_results is None:

    #     last_results = model.track(
    #         frame,
    #         persist=True,
    #         classes=[0, 2],      # person and car
    #         imgsz=960,           # faster than 1280
    #         conf=0.15,
    #         verbose=False
    #     )

    # results = last_results
    results = model.track(
        frame,
        persist=True,
        classes=[0,2],
        imgsz=640,
        conf=0.15,
        verbose=False
    )
    current_objects = []

    # -------------------
    # Process detections
    # -------------------
    for result in results:

        if result.boxes.id is None:
            continue

        ids = result.boxes.id.int().cpu().tolist()
        boxes = result.boxes.xyxy.int().cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()
        tracked_box = None

        for box, obj_id, cls in zip(boxes, ids, classes):

            x1, y1, x2, y2 = box

            h, w = frame.shape[:2]

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w - 1, x2)
            y2 = min(h - 1, y2)

            current_objects.append({
                "id": obj_id,
                "box": (x1, y1, x2, y2),
                "cls": cls
            })

            # Draw only selected object
            if selected_id == obj_id:
                tracked_box = (x1,y1,x2,y2)
                label = result.names[cls]

                color = (0, 255, 0)

                if cls == 2:
                    color = (255, 0, 0)

                cv2.rectangle(
                    # display_frame,
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    3
                )

                cv2.putText(
                    # display_frame,
                    frame,
                    f"{label} ID:{obj_id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

    # -------------------
    # Show frame
    # -------------------
    # cv2.imshow("Tracking",frame)
                # display_frame)
    display_frame = frame

    if tracked_box is not None:
        display_frame = target_crop(
                            frame,
                            tracked_box,
                            # output_size=(960,540),
                            # margin=100
                        )

    cv2.imshow("Tracking", display_frame)
    
    key = cv2.waitKey(1)

    if key == 27:  # ESC
        break

# -------------------
# Cleanup
# -------------------
cap.release()
cv2.destroyAllWindows()