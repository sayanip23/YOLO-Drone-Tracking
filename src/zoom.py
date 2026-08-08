import time
import threading
import queue
from ultralytics import YOLO
import cv2
from crop_feature import target_crop
from newreid_module import (
    compute_similarity,
    find_best_match_box,
    get_embedding,
    find_best_match,
    compute_gallery_similarity,
    add_embedding,
)
from gimbal_controller import GimbalController
import os

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# -------------------
# Load model
# -------------------
# model = YOLO("yolov8n.pt")
# model.to("cuda")
model = YOLO("yolov8n.engine")
# -------------------
# Open video
# -------------------
# cap = cv2.VideoCapture("../videos/mov1.mp4")
# cap = cv2.VideoCapture(0)
rtsp_url = "rtsp://192.168.8.25:8554/main.264"
cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
if not cap.isOpened():
    print("Failed to open RTSP stream")
    exit()

# frame_queue = queue.Queue(maxsize=1)
frame_lock = threading.Lock()
latest_frame = None
latest_frame_id = 0
running = True


# def capture_frames():
#     camera_frame_count = 0
#     camera_start_time = time.time()

#     frame_id = 0
#     while running:
#         ret, frame = cap.read()
#         if not ret:
#             continue

#         camera_frame_count += 1
#         elapsed = time.time() - camera_start_time
#         if elapsed >= 1.0:
#             print(f"Camera FPS: {camera_frame_count / elapsed:.2f}")
#             camera_frame_count = 0
#             camera_start_time = time.time()

#         frame_id += 1
#         if frame_queue.full():
#             frame_queue.get_nowait()
#         frame_queue.put((frame_id, frame))

def capture_frames():
    global latest_frame, latest_frame_id
    camera_frame_count = 0
    camera_start_time = time.time()

    frame_id = 0
    while running:
        # ret, frame = cap.read()
        # if not ret:
        #     continue
        ret = cap.grab()
        if not ret:
            continue
        ret, frame = cap.retrieve()
        if not ret:
            continue

        camera_frame_count += 1
        elapsed = time.time() - camera_start_time
        if elapsed >= 1.0:
            # print(f"Camera FPS: {camera_frame_count / elapsed:.2f}")
            camera_frame_count = 0
            camera_start_time = time.time()

        frame_id += 1
        with frame_lock:
            latest_frame = frame
            latest_frame_id = frame_id

# # -------------------
# Globals
# -------------------
current_objects = []

tracked_box = None
frame_count = 0
display_id = None
selected_id = None
# target_embedding=None
target_embeddings = []
MAX_EMBEDDINGS = 10

embedding_update_counter = 0
EMBEDDING_UPDATE_INTERVAL = 5
# for stopping botsort
tracking_mode = "TRACK"  # TRACK or LOST
lost_counter = 0
LOST_THRESHOLD = 2
matched_box = None

last_target_box = None
LOST_SEARCH_RADIUS = 150
lost_start_time = None
LOST_TIMEOUT = 15.0
# -------------------
# Mouse click callback
# -------------------


def compute_iou(boxA, boxB):

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])

    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    union = areaA + areaB - inter

    if union == 0:
        return 0

    return inter / union


def mouse_callback(event, x, y, flags, param):

    # global selected_id

    global selected_id, target_embeddings, display_id
    

    # Existing person selection code continues below
    if event == cv2.EVENT_LBUTTONDOWN:
        

    # ZOOM +
        if 380 <= x <= 490 and 20 <= y <= 60:
            print("ZOOM + clicked")
            gimbal.zoom_in()
            return

    # ZOOM -
        if 510 <= x <= 620 and 20 <= y <= 60:
            print("ZOOM - clicked")
            gimbal.zoom_out()
            return

        best_dist = float("inf")
        best_id = None

        for obj in current_objects:

            x1, y1, x2, y2 = obj["box"]

            margin = 30

            if x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin:

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                dist = (cx - x) ** 2 + (cy - y) ** 2

                if dist < best_dist:
                    best_dist = dist



                    best_id = obj["id"]

        if best_id is not None:

            selected_id = best_id
            display_id = best_id
            target_embeddings.clear()
            embedding_update_counter = 0
            print("Selected ID:", display_id)


# -------------------
# Window
# -------------------
cv2.namedWindow("Tracking")
cv2.setMouseCallback("Tracking", mouse_callback)

capture_thread = threading.Thread(target=capture_frames, daemon=True)
capture_thread.start()

# //fps
fps_counter = 0
fps = 0
fps_start = time.time()

gimbal = GimbalController("/dev/ttyUSB0", 57600)
# -------------------
# Main loop
# -------------------

while True:
    # for _ in range(2):
    #     cap.grab()
    # # Get newest frame
    # ret, frame = cap.retrieve()

    # if not ret:
    #     print("Frame not received")
    #     continue
    # Resize to reduce CPU load

    # if frame_queue.empty():
    #     continue
    # frame_count, frame = frame_queue.get()
    with frame_lock:
        if latest_frame is None:
            continue
        frame = latest_frame
        frame_count = latest_frame_id


    frame = cv2.resize(frame, (640, 360))
    # display_frame = frame.copy()
    # frame_count += 1
    if tracking_mode == "TRACK":
        results = model.track(
            frame,
            persist=True,
            tracker="botsort.yaml",
            classes=[0],
            iou=0.45,
            imgsz=640,
            conf=0.15,
            # device="cuda",
            verbose=False,
        )
    else:
        results = model.predict(
            frame, classes=[0, 1], imgsz=640, conf=0.15,verbose=False
        )
    current_objects = []

    # -------------------
    # Process detections
    # -------------------
    for result in results:
        boxes = result.boxes.xyxy.int().cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()

        if tracking_mode == "TRACK":

            if result.boxes.id is None:
                continue
            ids = result.boxes.id.int().cpu().tolist()
        else:
            ids = list(range(len(boxes)))

        tracked_box = None

        for box, obj_id, cls in zip(boxes, ids, classes):
            x1, y1, x2, y2 = box
            h, w = frame.shape[:2]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w - 1, x2)
            y2 = min(h - 1, y2)
            current_objects.append({"id": obj_id, "box": (x1, y1, x2, y2), "cls": cls})

            # for debugging
            # similarity = None

            # # if target_embedding is not None:
            # if len(target_embeddings) > 0:
            #     curr_emb = get_embedding(frame, (x1, y1, x2, y2))

            #     if curr_emb is not None:
            #         # similarity = compute_similarity(target_embedding, curr_emb)
            #         similarity = compute_gallery_similarity(target_embeddings, curr_emb)
            # debug

            similarity = None
            curr_emb = None

            if selected_id == obj_id and len(target_embeddings) > 0:
                curr_emb = get_embedding(frame, (x1, y1, x2, y2))

                if curr_emb is not None:
                    similarity = compute_gallery_similarity(target_embeddings, curr_emb)


            # Draw only selected object
            if selected_id == obj_id:
                if similarity is not None:
                    if similarity < 0.50:
                        lost_counter += 1
                    else:
                        lost_counter = 0
                    if lost_counter >= LOST_THRESHOLD:
                        print("Tracker unreliable")
                        tracking_mode = "LOST"
                        lost_start_time = time.time()
                        selected_id = None
                        display_id = None
                        lost_counter = 0

                if len(target_embeddings) == 0:

                    emb = get_embedding(frame, (x1, y1, x2, y2))

                    if emb is not None:
                        add_embedding(target_embeddings, emb, MAX_EMBEDDINGS)
                elif len(target_embeddings) < MAX_EMBEDDINGS:
                    embedding_update_counter += 1
                    # print("counter =", embedding_update_counter)
                    if embedding_update_counter % EMBEDDING_UPDATE_INTERVAL == 0:
                        # embedding_update_counter = 0
                        pad = 10
                        h, w = frame.shape[:2]
                        fully_visible = (
                            x1 > pad and y1 > pad and x2 < w - pad and y2 < h - pad
                        )
                        crop_wide_enough = (x2 - x1) > 40
                        crop_tall_enough = (y2 - y1) > 80
                        if crop_wide_enough and crop_tall_enough:
                            # new_emb = get_embedding(frame, (x1, y1, x2, y2))
                            new_emb = curr_emb
                            if new_emb is not None:
                                gallery_sim = compute_gallery_similarity(
                                    target_embeddings, new_emb
                                )

                                if 0.55 < gallery_sim < 0.90:
                                    add_embedding(
                                        target_embeddings, new_emb, MAX_EMBEDDINGS
                                    )

                                else:
                                    print(
                                        "Embedding rejected, similarity =", gallery_sim
                                    )

                tracked_box = (x1, y1, x2, y2)

                # Frame center
                frame_h, frame_w = frame.shape[:2]
                frame_cx = frame_w // 2
                frame_cy = frame_h // 2

# Target box center 
                target_cx = (x1 + x2) // 2
                target_cy = (y1 + y2) // 2

# Draw frame center
                cv2.circle(frame, (frame_cx, frame_cy), 8, (0, 255, 0), -1)

# Draw target center
                cv2.circle(frame, (target_cx, target_cy), 8, (0, 0, 255), -1)

# Draw line between them
                cv2.line(
                        frame,
                        (frame_cx, frame_cy),
                        (target_cx, target_cy),
                        (255, 255, 0),
                        2
                    )

                last_target_box = tracked_box
                gimbal.update(tracked_box, frame.shape)

            label = result.names[cls]

            # Selected object
            if tracking_mode == "TRACK" and selected_id == obj_id:
                color = (0, 255, 0)  # Green
                id_to_show = display_id
                if similarity is not None:
                    text = f"{label} ID:{display_id} S:{similarity:.2f}"
                else:
                    text = f"{label} ID:{display_id}"  # Show original ID

            # Other objects
            else:
                color = (255, 0, 0)  # Blue
                id_to_show = obj_id
                if similarity is not None:
                    text = f"{label} ID:{obj_id} S:{similarity:.2f}"
                else:
                    text = f"{label} ID:{obj_id}"  # Show their own IDs

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

            # Draw ID
            cv2.putText(
                frame,
                # f"{label} ID:{id_to_show}",
                text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )
    if tracking_mode == "REASSIGN":
        best_iou = 0
        best_id = None

        for obj in current_objects:
            if obj["cls"] != 0:
                continue
            iou = compute_iou(matched_box, obj["box"])
            if iou > best_iou:
                best_iou = iou
                best_id = obj["id"]

        if best_id is not None:

            selected_id = best_id
            display_id = best_id

            tracking_mode = "TRACK"
            lost_start_time = None
            print("Tracker Reassigned:", selected_id)

    if tracking_mode == "LOST":

    # Check whether LOST has lasted 15 seconds
        if (
            lost_start_time is not None
            and time.time() - lost_start_time >= LOST_TIMEOUT
        ):

            print("Target not found for 15 seconds. Resetting system.")

        # Reset target
            selected_id = None
            display_id = None

        # Reset ReID
            target_embeddings.clear()
            embedding_update_counter = 0

        # Reset tracking variables
            tracked_box = None
            matched_box = None
            last_target_box = None
            lost_counter = 0
            ost_start_time = None

        # Back to normal tracking mode
            tracking_mode = "TRACK"

        else:

            matched_box = find_best_match_box(
                frame,
                current_objects,
                target_embeddings,
                last_target_box,
                LOST_SEARCH_RADIUS
            )

            if matched_box is not None:

                print("Target Found")

                tracking_mode = "REASSIGN"
    if (
        tracking_mode == "TRACK"
        and (selected_id is not None)
        and selected_id not in ids
    ):
        new_id = find_best_match(frame, current_objects, target_embeddings)
        if new_id is not None:
            selected_id = new_id
            display_id = new_id
        else:
            tracking_mode = "LOST"
            lost_start_time = time.time()
            selected_id = None
            display_id = None
            matched_box = None
    display_frame = frame

    
    # //fps
    fps_counter += 1
    elapsed = time.time() - fps_start
    if elapsed >= 1.0:
        fps = fps_counter / elapsed
        fps_counter = 0
        fps_start = time.time()

    cv2.putText(
        display_frame,
        f"FPS: {fps:.2f}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        display_frame,
        f"MODE: {tracking_mode}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        3,
    )
    # Zoom In button
    cv2.rectangle(frame, (380, 20), (490, 60), (255, 255, 255), 2)
    cv2.putText(
        frame,
        "ZOOM +",
        (390, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

# Zoom Out button
    cv2.rectangle(frame, (510, 20), (620, 60), (255, 255, 255), 2)
    cv2.putText(
        frame,
        "ZOOM -",
        (520, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )
    cv2.imshow("Tracking", display_frame)

    key = cv2.waitKey(1)

    if key == 27:  # ESC
        break

# -------------------
# Cleanup
# -------------------
# cap.release()
# cv2.destroyAllWindows()
gimbal.close()
running = False
capture_thread.join(timeout=1)
cap.release()
cv2.destroyAllWindows()
