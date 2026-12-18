import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pycuda.autoinit  # creates the CUDA context
import pycuda.driver as cuda
import tensorrt as trt

from vision.detector_interface import BoundingBox, Detection, Detector

MODEL_DIR = Path(__file__).resolve().parents[2] / "model"
ONNX_PATH = MODEL_DIR / "model_224x128_v2.onnx"
# Built from the ONNX file if missing. Delete it after exporting a new model.
ENGINE_PATH = MODEL_DIR / "model_224x128_v2.engine"

# Network input size, must match the model files above
INPUT_WIDTH = 224
INPUT_HEIGHT = 128

# Camera frames are 4x larger than the network input, then averaged down in
# _preprocess. The camera pipeline does not average when it resizes: asking it
# directly for the input size makes the box size jitter and misses targets.
FRAME_WIDTH = 4 * INPUT_WIDTH
FRAME_HEIGHT = 4 * INPUT_HEIGHT

# Normalization used for the training: (x / 255 - mean) / std, on RGB images.
# Written as x * SCALE + BIAS.
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)
SCALE = 1 / (255 * STD)
BIAS = -MEAN / STD

INPUT_NAME = "x"
OUTPUT_NAMES = ("heat", "reg", "obj")


class TargetDetector(Detector):
    """Finds the target with a CNN, run on the GPU by TensorRT."""

    def __init__(self, threshold: float = 0.5) -> None:
        """
        Args:
            threshold: minimum probability, from 0 to 1, that a target is
                visible. Below it, nothing is detected.
        """
        self.threshold = threshold
        self.cuda_context = pycuda.autoinit.context
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.engine = self._load_engine()
        self.execution_context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        # One buffer in CPU memory and one in GPU memory per input / output
        self.host_buffers: Dict[str, np.ndarray] = {}
        self.device_buffers: Dict[str, cuda.DeviceAllocation] = {}
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            self.host_buffers[name] = cuda.pagelocked_empty(shape, dtype)
            self.device_buffers[name] = cuda.mem_alloc(self.host_buffers[name].nbytes)
        # GPU addresses, in the order of the engine bindings
        self.bindings = [
            int(self.device_buffers[self.engine.get_binding_name(i)])
            for i in range(self.engine.num_bindings)
        ]

        input_shape = self.host_buffers[INPUT_NAME].shape
        if input_shape != (1, 3, INPUT_HEIGHT, INPUT_WIDTH):
            raise ValueError(f"Unexpected model input shape: {input_shape}")

    def detect(self, image: np.ndarray) -> Optional[Detection]:
        outputs = self._infer(self._preprocess(image))
        box, confidence = self._postprocess(outputs)

        if confidence < self.threshold:
            return None

        height, width = image.shape[:2]
        x1, y1, x2, y2 = box
        return Detection(
            bbox=BoundingBox(
                float(x1 * width),
                float(y1 * height),
                float(x2 * width),
                float(y2 * height),
            ),
            label="target",
            confidence=confidence,
        )

    # ---------------------------------------
    # Engine
    # ---------------------------------------

    def _load_engine(self) -> trt.ICudaEngine:
        if not ENGINE_PATH.exists():
            return self._build_engine()

        with trt.Runtime(self.logger) as runtime:
            engine = runtime.deserialize_cuda_engine(ENGINE_PATH.read_bytes())
        if engine is None:
            raise RuntimeError(
                f"Could not load {ENGINE_PATH}. If it was built with another "
                "TensorRT version, delete it to build it again."
            )
        return engine

    def _build_engine(self) -> trt.ICudaEngine:
        """Build the engine from the ONNX file and save it."""
        print(f"Building {ENGINE_PATH.name}, this takes a few minutes...", flush=True)
        start = time.monotonic()

        builder = trt.Builder(self.logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, self.logger)
        if not parser.parse(ONNX_PATH.read_bytes()):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(f"Could not parse {ONNX_PATH}: {errors}")

        config = builder.create_builder_config()
        config.max_workspace_size = 1 << 29  # bytes
        if builder.platform_has_fast_fp16:
            # About 2x faster on the Jetson Nano, with the same boxes
            config.set_flag(trt.BuilderFlag.FP16)

        engine = builder.build_engine(network, config)
        if engine is None:
            raise RuntimeError(f"Could not build an engine from {ONNX_PATH}")

        ENGINE_PATH.write_bytes(engine.serialize())
        print(f"Engine built in {time.monotonic() - start:.0f} s")
        return engine

    def _infer(self, network_input: np.ndarray) -> Dict[str, np.ndarray]:
        """Run the network. The outputs are overwritten by the next call."""
        # A CUDA context is only active in the thread that created it, but the
        # detector is created in the main thread and used by the vision worker.
        self.cuda_context.push()
        try:
            np.copyto(self.host_buffers[INPUT_NAME], network_input)
            cuda.memcpy_htod_async(
                self.device_buffers[INPUT_NAME],
                self.host_buffers[INPUT_NAME],
                self.stream,
            )
            self.execution_context.execute_async_v2(self.bindings, self.stream.handle)
            for name in OUTPUT_NAMES:
                cuda.memcpy_dtoh_async(
                    self.host_buffers[name], self.device_buffers[name], self.stream
                )
            self.stream.synchronize()
        finally:
            cuda.Context.pop()

        return {name: self.host_buffers[name] for name in OUTPUT_NAMES}

    # ---------------------------------------
    # Before / after the network
    # ---------------------------------------

    @staticmethod
    def _preprocess(image: np.ndarray) -> np.ndarray:
        """BGR image -> normalized RGB float32 array of shape (1, 3, H, W)."""
        if image.shape[:2] != (INPUT_HEIGHT, INPUT_WIDTH):
            image = cv2.resize(
                image, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_AREA
            )
        blob = cv2.dnn.blobFromImage(image, swapRB=True)
        blob *= SCALE
        blob += BIAS
        return blob

    @staticmethod
    def _postprocess(outputs: Dict[str, np.ndarray]) -> Tuple[np.ndarray, float]:
        """
        Network outputs -> box (x1, y1, x2, y2) as fractions of the image, and
        probability that a target is visible.

        The network splits the image into a grid. "heat" scores each cell, and
        "reg" holds for each one the offset of the box center from the cell
        center and the log of the box size, in cells. "obj" is the logit of
        the probability.
        """
        heat = outputs["heat"][0, 0]
        rows, columns = heat.shape
        row, column = np.unravel_index(int(np.argmax(heat)), heat.shape)

        dx, dy, log_width, log_height = outputs["reg"][0, :, row, column]
        center_x = (column + 0.5 + dx) / columns
        center_y = (row + 0.5 + dy) / rows
        width = np.exp(np.clip(log_width, -6, 6)) / columns
        height = np.exp(np.clip(log_height, -6, 6)) / rows

        box = np.array([
            center_x - width / 2,
            center_y - height / 2,
            center_x + width / 2,
            center_y + height / 2,
        ])
        confidence = 1 / (1 + np.exp(-float(outputs["obj"].ravel()[0])))
        return np.clip(box, 0, 1), float(confidence)
