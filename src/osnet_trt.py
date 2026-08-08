import cv2
import numpy as np
import torch
import tensorrt as trt


class TensorRTFeatureExtractor:

    def __init__(self, engine_path):

        self.logger = trt.Logger(trt.Logger.WARNING)

        # -----------------------------
        # Load TensorRT engine
        # -----------------------------

        with open(engine_path, "rb") as f:

            self.runtime = trt.Runtime(self.logger)

            self.engine = self.runtime.deserialize_cuda_engine(
                f.read()
            )

        if self.engine is None:
            raise RuntimeError("Could not load TensorRT engine")

        # Create execution context ONCE
        self.context = self.engine.create_execution_context()

        self.input_name = "input"
        self.output_name = "embedding"

        print("TensorRT OSNet loaded")

    # =========================================================
    # PREPROCESS
    # =========================================================

    def preprocess(self, crop):

        # crop is already RGB in your current get_embedding()

        # Torchreid Resize((256,128))
        crop = cv2.resize(
            crop,
            (128, 256)
        )

        # uint8 -> float32
        # 0-255 -> 0-1
        crop = crop.astype(np.float32) / 255.0

        mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32
        )

        std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32
        )

        crop = (crop - mean) / std

        # HWC -> CHW
        crop = crop.transpose(2, 0, 1)

        # CHW -> BCHW
        crop = np.expand_dims(
            crop,
            axis=0
        )

        return np.ascontiguousarray(
            crop,
            dtype=np.float32
        )

    # =========================================================
    # INFERENCE
    # =========================================================

    def __call__(self, crop):
        # print("OSNET INFERENCE")
        input_np = self.preprocess(crop)

        # numpy -> GPU tensor
        trt_input = torch.from_numpy(
            input_np
        ).cuda()

        # Dynamic input shape
        self.context.set_input_shape(
            self.input_name,
            input_np.shape
        )

        output_shape = tuple(
            self.context.get_tensor_shape(
                self.output_name
            )
        )

        # Allocate output on GPU
        trt_output = torch.empty(
            output_shape,
            dtype=torch.float32,
            device="cuda"
        )

        # Tell TensorRT where input/output live
        self.context.set_tensor_address(
            self.input_name,
            trt_input.data_ptr()
        )

        self.context.set_tensor_address(
            self.output_name,
            trt_output.data_ptr()
        )

        # Run using PyTorch CUDA stream
        stream = torch.cuda.current_stream()

        success = self.context.execute_async_v3(
            stream.cuda_stream
        )

        if not success:
            raise RuntimeError(
                "TensorRT OSNet inference failed"
            )

        return trt_output
