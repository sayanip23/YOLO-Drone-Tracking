import cv2
import torch
import torchreid
from sklearn.metrics.pairwise import cosine_similarity

# Load OSNet
extractor = torchreid.utils.FeatureExtractor(
    # model_name='osnet_x0_25',
    model_name='osnet_x1_0',
    device='cuda' if torch.cuda.is_available() else 'cpu'
)


def get_embedding(frame, box):

    x1,y1,x2,y2 = box

    h,w = frame.shape[:2]

    x1=max(0,x1)
    y1=max(0,y1)
    x2=min(w-1,x2)
    y2=min(h-1,y2)

    crop1 = frame[y1:y2,x1:x2]
    # Remove some background from left and right
    margin_x = int(0.2 * (x2 - x1))
    margin_y=int(0.3*(y2-y1))
    x1 += margin_x
    x2 -= margin_x
    y1 += margin_y
    # y2 -= margin_y
    crop = frame[y1:y2,x1:x2]
    # print("YOLO crop size before trimming (H,W):", crop1.shape[:2])
    # print("YOLO crop size (H,W) after trimming:", crop.shape[:2])
    # Size of the crop obtained from YOLO bounding box
    # print("YOLO crop size (H,W):", crop.shape[:2])

    # crop_before_resized = cv2.resize(crop1, (128,256))
    # crop_after_resized = cv2.resize(crop, (128,256))

    # combined = cv2.hconcat([crop_before_resized,
    #                         crop_after_resized])

    # cv2.imshow("Before | After", combined)


    if crop.size==0:
        return None

    crop = cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)

    embedding = extractor(crop)
    # embedding = extractor(crop)
    # print("Embedding shape:", embedding.shape)
    # print("Embedding norm:", torch.norm(embedding).item())
    return embedding


def compute_similarity(emb1,emb2):

    return cosine_similarity(
        emb1.cpu().numpy(),
        emb2.cpu().numpy()
    )[0][0]


def find_best_match(frame,current_objects,target_embeddings):

    best_sim = 0
    best_id = None

    for obj in current_objects:

        emb = get_embedding(frame,obj["box"])

        if emb is None:
            continue

        sim = compute_gallery_similarity(target_embeddings, emb)

        if sim > best_sim:

            best_sim = sim
            best_id = obj["id"]
            
    # if best_id is not None:
    #     print(f"Reacquire match → ID {best_id} with sim {best_sim:.3f}")
    # else:
    #     print("No match found above threshold")

    if best_sim > 0.8:
        return best_id

    return None
def compute_gallery_similarity(target_embeddings, emb):

    if len(target_embeddings) == 0:
        return 0

    similarities = []

    for target_emb in target_embeddings:
        sim = compute_similarity(target_emb, emb)
        similarities.append(sim)

    # return max(similarities)
    return sum(similarities) / len(similarities)
