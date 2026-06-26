from tracker.target import Target

class TargetManager:

    def __init__(self):
        self.targets = {}
        self.next_target_id = 1

    def add_target(self,
                   botsort_id, 
                   histogram):
        if botsort_id in self.targets:
            return
    
        self.targets[botsort_id] = Target(
        botsort_id,
        self.next_target_id,
        histogram
    )

        self.next_target_id += 1

    def is_target(self,
                  botsort_id):
        
        return botsort_id in self.targets
    
    def get_target_number(self,
                          botsort_id):
        
        return self.targets[botsort_id].target_id
    
    def mark_lost(self,
                  botsort_id):
        
        if botsort_id not in self.targets:
            return
        target = self.targets[botsort_id]

        target.missed_frames += 1

        if target.missed_frames >= 10:
            target.lost = True    
            
    def recover_target(self,
                       old_id,
                       new_id):
        target = self.targets[old_id]

        target.botsort_id = new_id
        target.lost = False
        target.botsort_id = new_id

        self.targets[new_id] = target

        del self.targets[old_id]
    