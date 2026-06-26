
from ultralytics import YOLO
import cv2
from crop_feature import target_crop
import time
import os
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
from tracker.target_manager import TargetManager
manager = TargetManager()
from tracker.recovery import recover_targets
from histogram import get_histogram
from tracker.mouse_callback import mouse_callback
from tracker.utils import get_label
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# -------------------
# Load model
# -------------------
model = YOLO("yolov8n.pt")

# -------------------
# Open video
# -------------------
url = "rtsp://192.168.8.25:8554/main.264"

#cap = cv2.VideoCapture("../videos/test_video.mp4")
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
if not cap.isOpened():
    print("Could not open stream")
    exit()
# # -------------------
# Globals
# -------------------
current_objects = []
tracked_box = None


frame = None
frame_count = 0
last_results = None

# -------------------
# Window
# -------------------
cv2.namedWindow("Tracking")



# -------------------
# Main loop
# -------------------
param = {
    "frame": None,
    "objects": [],
    "manager": manager
}

cv2.setMouseCallback(
    "Tracking",
    mouse_callback,
    param
)

prev = time.time()
while True:
    for _ in range(2):
        cap.grab()
# Get newest frame
    ret, frame = cap.retrieve()

    if not ret:
        print("Frame not received")
        continue
# Resize to reduce CPU load
    frame = cv2.resize(frame,(960,540))

    # -------- Measure FPS --------
    now = time.time()
    fps = 1 / (now - prev)
    prev = now
    print(f"Pipeline FPS: {fps:.2f}")
    # -----------------------------

    # display_frame = frame.copy()
    frame_count += 1
    start = time.time()
    results = model.track(
        frame,
        persist=True,
        tracker="botsort.yaml",
        classes=[0,2],
        imgsz=640,
        conf=0.15,
        verbose=False
    )
    print(f"YOLO inference time: {time.time() - start:.3f} sec")
    current_objects = []

    # -------------------
    # Process detections
    # -------------------
    for result in results:

        if result.boxes.id is None:
            continue

        ids = result.boxes.id.int().cpu().tolist()
        for old_id in list(manager.targets.keys()):
            if old_id not in ids:
                manager.mark_lost(old_id)
        
        boxes = result.boxes.xyxy.int().cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()
        tracked_box = None
        
        for box, obj_id, cls in zip(boxes, ids, classes):
            

            current_hist = None
            
            x1, y1, x2, y2 = box
            width = x2 - x1

            height = y2 - y1

            torso_x1 = x1 + int(0.20 * width)
            torso_x2 = x2 - int(0.20 * width)

            torso_y1 = y1 + int(0.25 * height)
            torso_y2 = y1 + int(0.70 * height)

            cv2.rectangle(
               frame,
               (torso_x1, torso_y1),
               (torso_x2, torso_y2),
               (0, 255, 255),
                2
            )

            h, w = frame.shape[:2]

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w - 1, x2)
            y2 = min(h - 1, y2)

            

            if manager.targets:
                current_hist = get_histogram(
                frame,
                (x1,y1,x2,y2)
           )

            if current_hist is not None and not manager.is_target(obj_id):

                recover_targets(
                 manager,
                 current_hist,
                 obj_id
            )
            
            

            current_objects.append({
                "id": obj_id,
                "box": (x1, y1, x2, y2),
                "cls": cls
            })

            # Draw only selected object
            if manager.is_target(obj_id):
                print(
                    "Target",
                    manager.get_target_number(obj_id),
                    "- > BOTSORT ID",
                    obj_id
                )

                manager.targets[obj_id].missed_frames = 0
                manager.targets[obj_id].lost = False

                if current_hist is not None:
                    manager.targets[obj_id].histogram = current_hist
                tracked_box = (x1,y1,x2,y2)
                manager.targets[obj_id].last_box = (
                    x1,
                    y1,
                    x2,
                    y2
                )

                manager.targets[obj_id].class_id = cls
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
                
                text = (
                    f"Target {manager.get_target_number(obj_id)} "
                    f"BOT:{obj_id}"
                )

                cv2.putText(
                 
                    frame,
                    text,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2,
                    
                    
                )
        
    display_frame = frame

    if tracked_box is not None:
        display_frame = target_crop(
                            frame,
                            tracked_box,
                            # output_size=(960,540),
                            # margin=100
                        )
    param["frame"] = frame
    param["objects"] = current_objects

    

    cv2.imshow("Tracking", display_frame)
    
    key = cv2.waitKey(1)

    if key == 27:  # ESC
        break

# -------------------
# Cleanup
# -------------------
cap.release()
cv2.destroyAllWindows()