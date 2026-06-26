import cv2

def recover_targets(
        manager,
        current_hist,
        current_id,
        threshold=0.65
        ):

    for old_id in list(manager.targets):
        target = manager.targets[old_id]

        if not target.lost:
            continue

        score = cv2.compareHist(
            target.histogram,
            current_hist,
            cv2.HISTCMP_CORREL
        )
        
        print(
            "Target",
            target.target_id,
            "score =",
            score
        )
        
        if score > threshold:

            manager.recover_target(
                old_id,
                current_id
            )

            #update apppearance
            target.histogram = current_hist

            
            print(
                "Recovered Target",
                target.target_id
            )

            break