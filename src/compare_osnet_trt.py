import cv2
import numpy as np
import torch
import torchreid
import torch.nn.functional as F
import tensorrt as trt


# ============================================================
# 1. PREPROCESSING
# ============================================================

def preprocess(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise RuntimeError(f"Could not load {image_path}")

    # Same as your current get_embedding()
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Torchreid Resize((256, 128))
    # OpenCV uses (width, height)
    image = cv2.resize(image, (128, 256))

    # Same numerical scaling as ToTensor()
    image = image.astype(np.float32) / 255.0

    mean = np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32
    )

    std = np.array(
        [0.229, 0.224, 0.225],
        dtype=np.float32
    )

    image = (image - mean) / std

    # HWC -> CHW
    image = image.transpose(2, 0, 1)

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    return np.ascontiguousarray(image, dtype=np.float32)


# ============================================================
# 2. LOAD IMAGE
# ============================================================

input_np = preprocess("../images/person.avif")

print("Input shape:", input_np.shape)


# ============================================================
# 3. PYTORCH OSNET
# ============================================================

extractor = torchreid.utils.FeatureExtractor(
    model_name="osnet_x1_0",
    device="cuda"
)

model = extractor.model
model.eval()

torch_input = torch.from_numpy(input_np).cuda()

with torch.no_grad():
    pytorch_embedding = model(torch_input)

print("PyTorch output:", pytorch_embedding.shape)


# ============================================================
# 4. LOAD TENSORRT ENGINE
# ============================================================

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

with open("osnet_x1_0.engine", "rb") as f:

    runtime = trt.Runtime(TRT_LOGGER)

    engine = runtime.deserialize_cuda_engine(
        f.read()
    )

if engine is None:
    raise RuntimeError("Failed to load TensorRT engine")

context = engine.create_execution_context()

print("TensorRT engine loaded")


# ============================================================
# 5. SET INPUT SHAPE
# ============================================================

input_name = "input"
output_name = "embedding"

context.set_input_shape(
    input_name,
    input_np.shape
)

print(
    "TRT input shape:",
    context.get_tensor_shape(input_name)
)

print(
    "TRT output shape:",
    context.get_tensor_shape(output_name)
)


# ============================================================
# 6. CREATE GPU INPUT/OUTPUT TENSORS
# ============================================================

# We use PyTorch tensors for GPU memory allocation.
# TensorRT will directly read/write these GPU buffers.

trt_input = torch.from_numpy(
    input_np
).cuda()


output_shape = tuple(
    context.get_tensor_shape(output_name)
)

trt_output = torch.empty(
    output_shape,
    dtype=torch.float32,
    device="cuda"
)


# ============================================================
# 7. GIVE TENSORRT GPU MEMORY ADDRESSES
# ============================================================

context.set_tensor_address(
    input_name,
    trt_input.data_ptr()
)

context.set_tensor_address(
    output_name,
    trt_output.data_ptr()
)


# ============================================================
# 8. RUN TENSORRT
# ============================================================

stream = torch.cuda.current_stream()

success = context.execute_async_v3(
    stream.cuda_stream
)

if not success:
    raise RuntimeError("TensorRT inference failed")

# Wait for inference to finish
torch.cuda.synchronize()

print("TensorRT output:", trt_output.shape)


# ============================================================
# 9. COMPARE EMBEDDINGS
# ============================================================

similarity = F.cosine_similarity(
    pytorch_embedding,
    trt_output,
    dim=1
).item()


max_difference = torch.max(
    torch.abs(
        pytorch_embedding - trt_output
    )
).item()


print()
print("================================")
print("PyTorch OSNet vs TensorRT OSNet")
print("================================")

print(
    f"Cosine similarity : {similarity:.8f}"
)

print(
    f"Max difference    : {max_difference:.8f}"
)
