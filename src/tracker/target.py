class Target:

    def __init__(self, 
                 botsort_id,
                 target_id,
                 histogram):
        
        self.botsort_id = botsort_id
        self.target_id = target_id
        self.histogram = histogram
        self.last_box = None
        self.class_id = None
        self.lost = False
        self.missed_frames = 0