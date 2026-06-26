from ultralytics import YOLO
import cv2

# -------------------
# Load model
# -------------------
# model = YOLO("../models/yolov8m.pt")
model = YOLO("yolov8n.pt")
# -------------------
# Open video
# -------------------
cap = cv2.VideoCapture("../videos/test_video.mp4")

# -------------------
# Globals
# -------------------
current_objects = []
selected_id = None


# -------------------
# Mouse click callback
# -------------------
def mouse_callback(event, x, y, flags, param):
    global selected_id

    if event == cv2.EVENT_LBUTTONDOWN:

        for obj in current_objects:

            x1, y1, x2, y2 = obj["box"]

            if x1 <= x <= x2 and y1 <= y <= y2:

                selected_id = obj["id"]

                print("Selected ID:", selected_id)

                break


cv2.namedWindow("Tracking")
cv2.setMouseCallback("Tracking", mouse_callback)


# -------------------
# Main loop
# -------------------
while True:

    ret, frame = cap.read()

    if not ret:
        break

    display_frame = frame.copy()

    current_objects = []

    # ByteTrack
    results = model.track(
        frame,
        persist=True,
        classes=[0,2],      # person and car
        imgsz=1280,
        conf=0.15,
        verbose=False
    )

    for result in results:

        if result.boxes.id is None:
            continue

        ids = result.boxes.id.int().cpu().tolist()
        boxes = result.boxes.xyxy.int().cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()

        for box, obj_id, cls in zip(boxes, ids, classes):

            x1, y1, x2, y2 = box

            current_objects.append({
                "id": obj_id,
                "box": (x1,y1,x2,y2),
                "cls": cls
            })

            # Draw only selected object
            if selected_id == obj_id:

                label = result.names[cls]

                color = (0,255,0)

                if cls == 2:
                    color = (255,0,0)

                cv2.rectangle(
                    display_frame,
                    (x1,y1),
                    (x2,y2),
                    color,
                    3
                )

                cv2.putText(
                    display_frame,
                    f"{label} ID:{obj_id}",
                    (x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

    cv2.imshow("Tracking", display_frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()