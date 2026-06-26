import cv2

def get_histogram(frame, box):

    x1, y1, x2, y2 = box

    width = x2 - x1
    height = y2 - y1

    # -------------------
    # Torso region
    # -------------------
    torso_x1 = x1 + int(0.20 * width)
    torso_x2 = x2 - int(0.20 * width)

    torso_y1 = y1 + int(0.25 * height)
    torso_y2 = y1 + int(0.70 * height)

    roi = frame[
        torso_y1:torso_y2,
        torso_x1:torso_x2
    ]

    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2HSV
    )

    hist = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        [30, 32],
        [0, 180, 0, 256]
    )

    cv2.normalize(hist, hist)

    return hist