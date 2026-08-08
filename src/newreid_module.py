import cv2
import torch
import torch.nn.functional as F
from osnet_trt import TensorRTFeatureExtractor
extractor = TensorRTFeatureExtractor(
    "osnet_x1_0.engine"
)

def get_embedding(frame, box):
    x1, y1, x2, y2 = box
    h, w = frame.shape[:2]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w - 1, x2)
    y2 = min(h - 1, y2)
    crop1 = frame[y1:y2, x1:x2]
    margin_x = int(0.2 * (x2 - x1))
    x1 += margin_x
    x2 -= margin_x
    # y1 += margin_y
    # y2 -= margin_y
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    embedding = extractor(crop)
    return embedding


def compute_similarity(emb1, emb2):
    return F.cosine_similarity(emb1, emb2, dim=1).item()


def find_best_match(frame, current_objects, target_embeddings):
    best_sim = 0
    best_id = None
    for obj in current_objects:
        if obj["cls"] != 0:
            continue
        emb = get_embedding(frame, obj["box"])
        if emb is None:
            continue
        sim = compute_gallery_similarity(target_embeddings, emb)
        if sim > best_sim:
            best_sim = sim
            best_id = obj["id"]
    if best_sim > 0.75:
        return best_id
    return None


def compute_gallery_similarity(target_embeddings, emb):
    if len(target_embeddings) == 0:
        return 0
    similarities = []
    for target_emb in target_embeddings:
        sim = compute_similarity(target_emb, emb)
        similarities.append(sim)
    top3 = sorted(similarities, reverse=True)[:3]
    return sum(top3) / len(top3)
    # return max(similarities)
    # return sum(similarities) / len(similarities)


def add_embedding(target_embeddings, new_emb, max_embeddings):
    # Gallery already full
    if len(target_embeddings) >= max_embeddings:
        return False
    # First embedding
    if len(target_embeddings) == 0:
        target_embeddings.append(new_emb)
        print(f"Stored embedding 1/{max_embeddings}")
        return True
    # Check duplicates
    similarities = []
    for emb in target_embeddings:
        similarities.append(compute_similarity(emb, new_emb))
    # Already represented
    if max(similarities) > 0.95:
        print("Duplicate appearance")
        return False
    target_embeddings.append(new_emb)
    print(f"Stored embedding {len(target_embeddings)}/{max_embeddings}")
    return True


def find_best_match_box(frame,current_objects,target_embeddings,last_target_box,search_radius):
    best_sim = 0
    best_box = None
    # Safety check
    if last_target_box is None:
        return None
    # Center of target's last known box
    last_cx = (last_target_box[0] + last_target_box[2]) / 2
    last_cy = (last_target_box[1] + last_target_box[3]) / 2
    for obj in current_objects:
        # Only persons
        if obj["cls"] != 0:
            continue
        x1, y1, x2, y2 = obj["box"]
        # Center of currently detected person
        curr_cx = (x1 + x2) / 2
        curr_cy = (y1 + y2) / 2
        dx = curr_cx - last_cx
        dy = curr_cy - last_cy
        if dx * dx + dy * dy > search_radius * search_radius:
            continue
        # Only nearby people reach OSNet
        emb = get_embedding(frame, obj["box"])
        if emb is None:
            continue
        sim = compute_gallery_similarity(
            target_embeddings,
            emb
        )
        if sim > best_sim:
            best_sim = sim
            best_box = obj["box"]
    if best_sim > 0.75:
        return best_box
    return None
