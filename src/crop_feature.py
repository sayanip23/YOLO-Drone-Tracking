import cv2
import numpy as np

def target_crop(frame, box,
                output_size=(960,540)):

    x1, y1, x2, y2 = box

    h, w = frame.shape[:2]

    # Fixed surroundings (in pixels)
    SURROUND_X = 100
    SURROUND_Y = 100

    # Expand bounding box
    x1 = max(0, x1 - SURROUND_X)
    y1 = max(0, y1 - SURROUND_Y)

    x2 = min(w - 1, x2 + SURROUND_X)
    y2 = min(h - 1, y2 + SURROUND_Y)

    # Crop person + surroundings
    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return frame

    crop_h, crop_w = crop.shape[:2]

    # Create black background
    canvas = np.zeros(
        (output_size[1], output_size[0], 3),
        dtype=np.uint8
    )

    # Coordinates to place crop at center
    start_x = (output_size[0] - crop_w) // 2
    start_y = (output_size[1] - crop_h) // 2

    # Ensure crop doesn't go outside canvas
    start_x = max(0, start_x)
    start_y = max(0, start_y)

    end_x = min(output_size[0], start_x + crop_w)
    end_y = min(output_size[1], start_y + crop_h)

    # Adjust crop if needed
    crop = crop[:end_y-start_y, :end_x-start_x]

    # Paste crop onto black canvas
    canvas[start_y:end_y, start_x:end_x] = crop

    return canvas