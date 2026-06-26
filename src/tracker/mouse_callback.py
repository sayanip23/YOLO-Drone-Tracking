import cv2

from histogram import get_histogram
from tracker.recovery import recover_targets

def mouse_callback(
        event,
        x,
        y,
        flags,
        param):
    
    frame = param["frame"]
    current_objects = param["objects"]
    manager = param["manager"]

    if event != cv2.EVENT_LBUTTONDOWN:
        return
    
    for obj in current_objects:

        x1,y1,x2,y2 = obj["box"]

        if x1 <= x <= x2 and y1 <= y <= y2:

            hist = get_histogram(
                frame,
                obj["box"]
            )
        
            recover_targets(
               manager,
               hist,
               obj["id"]
           
           )
           
            if not manager.is_target(obj["id"]):
             manager.add_target(
                 obj["id"],
                 hist
             )

            break