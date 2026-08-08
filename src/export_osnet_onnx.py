import torch
import torchreid


# --------------------------------------------------
# 1. Load OSNet using the same model as our project
# --------------------------------------------------

extractor = torchreid.utils.FeatureExtractor(
    model_name="osnet_x1_0",
    device="cuda" if torch.cuda.is_available() else "cpu",
)

# We only want the actual OSNet neural network.
# We are NOT exporting FeatureExtractor preprocessing.
model = extractor.model

model.eval()

device = next(model.parameters()).device

print("OSNet device:", device)


# --------------------------------------------------
# 2. Create example input
# --------------------------------------------------

# OSNet expects:
#
# batch × channels × height × width
#
# 1 × 3 × 256 × 128

dummy_input = torch.randn(
    1,
    3,
    256,
    128,
    device=device
)

print("Input shape:", dummy_input.shape)


# --------------------------------------------------
# 3. Test PyTorch output first
# --------------------------------------------------

with torch.no_grad():
    output = model(dummy_input)

print("Output shape:", output.shape)


# --------------------------------------------------
# 4. Export to ONNX
# --------------------------------------------------

torch.onnx.export(
    model,
    dummy_input,
    "osnet_x1_0.onnx",

    input_names=["input"],
    output_names=["embedding"],

    dynamic_axes={
        "input": {0: "batch"},
        "embedding": {0: "batch"},
    },

    opset_version=17,
    do_constant_folding=True,
)

print("OSNet ONNX export successful")
