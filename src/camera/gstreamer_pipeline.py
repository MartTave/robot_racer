
import gi
import cv2
import numpy as np
import queue
import time
from typing import Deque, NamedTuple, Sequence, Tuple

gi.require_version("Gst", "1.0")
# Needed to draw in on_draw_overlay (apt package: python3-gi-cairo)
gi.require_foreign("cairo")

from gi.repository import Gst

from control.state_estimate import StateEstimate
from vision.detector_interface import BoundingBox
from vision.vision_worker import VisionResult


# Camera settings used to record the training data. 
TRAINING_CAMERA_PROPS = (
    'exposuretimerange="4000000 4000000" '  # fixed 4 ms shutter (ns)
    'gainrange="1.0 16.0" '
    'ispdigitalgainrange="1 1" '
    "aeantibanding=0 "
    "wbmode=1 "
    "saturation=0.90"
)


# NamedTuple rather than dataclass: the Jetson runs Python 3.6.
class Frame(NamedTuple):
    """One camera image on its way to the vision worker."""

    frame_id: int
    timestamp: float  # time.monotonic() when the frame was received
    image: np.ndarray  # BGR uint8, shape (height, width, 3)


class GStreamerPipeline:
    """
    Jetson Nano camera pipeline.

    Branch 1:
        Camera -> resize -> appsink -> vision worker

    Branch 2:
        Camera -> overlay -> H264 encoder -> RTP/UDP
    """

    def __init__(
        self,
        model_detections: Deque[VisionResult],
        state_estimates: Deque[StateEstimate],
        host: str = "192.168.1.100",
        port: int = 5000,
        sensor_id: int = 0,
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
        vision_width: int = 224,
        vision_height: int = 128,
        stream_width: int = 1280,
        stream_height: int = 720,
        camera_props: str = TRAINING_CAMERA_PROPS,
    ) -> None:
        Gst.init(None)

        self.host = host
        self.port = port
        self.sensor_id = sensor_id

        self.width = width
        self.height = height
        self.fps = fps

        self.vision_width = vision_width
        self.vision_height = vision_height

        self.stream_width = stream_width
        self.stream_height = stream_height
        self.camera_props = camera_props

        # Latest frame waiting for the vision worker
        self.frame_queue: "queue.Queue[Frame]" = queue.Queue(maxsize=1)

        # Latest vision result, written by the vision worker. Only read here.
        self.model_detections = model_detections

        # Latest state estimate, written by the car controller. Only read here.
        self.state_estimates = state_estimates

        self.frame_id = 0
        self.running = False
        self.pipeline = None

    def build(self) -> None:

        # First branch: vision processing. nvvidconv cannot output BGR, so
        # videoconvert does the final BGRx -> BGR step on the small frame.
        # Second branch: video streaming with the detection overlay.
        pipeline_description = f"""
            nvarguscamerasrc sensor-id={self.sensor_id} {self.camera_props}
            !
            video/x-raw(memory:NVMM),
                format=NV12,
                width={self.width},
                height={self.height},
                framerate={self.fps}/1
            !
            tee name=t

            t.
            !
            queue leaky=downstream
                  max-size-buffers=1
            !
            nvvidconv
            !
            video/x-raw,
                format=BGRx,
                width={self.vision_width},
                height={self.vision_height}
            !
            videoconvert
            !
            video/x-raw,format=BGR
            !
            appsink name=vision_sink
                    emit-signals=true
                    max-buffers=1
                    drop=true
                    sync=false

            t.
            !
            queue
            !
            nvvidconv
            !
            video/x-raw,
                format=BGRx,
                width={self.stream_width},
                height={self.stream_height}
            !
            cairooverlay name=overlay
            !
            nvvidconv
            !
            video/x-raw(memory:NVMM),format=NV12
            !
            nvv4l2h264enc
                bitrate=4000000
                iframeinterval={self.fps}
            !
            h264parse
            !
            rtph264pay pt=96 config-interval=1
            !
            udpsink host={self.host}
                    port={self.port}
                    sync=false
        """

        self.pipeline = Gst.parse_launch(pipeline_description)

        # Connect application callbacks
        vision_sink = self.pipeline.get_by_name("vision_sink")
        overlay = self.pipeline.get_by_name("overlay")

        vision_sink.connect("new-sample", self.on_new_sample)
        overlay.connect("draw", self.on_draw_overlay)

    # ---------------------------------------
    # Branch 1: Receive frames for detection
    # ---------------------------------------

    def on_new_sample(self, sink: Gst.Element) -> Gst.FlowReturn:

        # take the waiting frame from the appsink
        sample = sink.emit("pull-sample")

        if sample is None:
            return Gst.FlowReturn.ERROR

        buffer = sample.get_buffer()

        # get access to the memory: The memory belongs to GStreamer, so you have to map it before reading
        success, map_info = buffer.map(Gst.MapFlags.READ)

        if not success:
            return Gst.FlowReturn.ERROR

        try:
            # Bytes per row, including any padding at the end of each row.
            stride = map_info.size // self.vision_height

            # turn the raw bytes onto an numpy array
            image = np.ndarray(
                shape=(self.vision_height, self.vision_width, 3),
                dtype=np.uint8,
                buffer=map_info.data,
                strides=(stride, 3, 1),
            ).copy()

        finally:
            buffer.unmap(map_info)

        self.frame_id += 1

        frame = Frame(
            frame_id=self.frame_id,
            timestamp=time.monotonic(),
            image=image,
        )

        # Keep only the newest frame.
        # send the frames to the queue that will be processed by the vision
        try:
            self.frame_queue.put_nowait(frame)
        except queue.Full:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass

            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass

        return Gst.FlowReturn.OK

    # ---------------------------------------
    # Branch 2: Draw latest detection and state estimate
    # ---------------------------------------

    def on_draw_overlay(self, overlay, context, timestamp, duration) -> None:

        # Don't display old results.
        oldest = time.monotonic() - 0.5

        context.set_line_width(3)
        context.select_font_face("Sans")
        context.set_font_size(22)

        model_detection = self.model_detections[-1]
        detection = model_detection.detection

        # Rate of the vision, in the top left corner
        sample_rate = model_detection.sample_rate
        if sample_rate is not None and model_detection.timestamp >= oldest:
            context.set_source_rgb(0.0, 1.0, 0.0)
            context.move_to(10, 30)
            context.show_text(f"vision: {sample_rate:.1f} Hz")

        # Model detection: solid green, label above the box
        if detection is not None and model_detection.timestamp >= oldest:
            if detection.confidence is not None:
                text = f"{detection.label} {detection.confidence:.2f}"
            else:
                text = detection.label

            x1, y1, _, _ = self._draw_box(context, detection.bbox, (0.0, 1.0, 0.0))
            context.move_to(x1, max(20, y1 - 8))
            context.show_text(text)

        # State estimate: dashed magenta, label below the box. Drawn last, so
        # that the detection shows through the gaps when the boxes coincide.
        state_estimate = self.state_estimates[-1]
        estimate = state_estimate.detection

        if estimate is not None and state_estimate.timestamp >= oldest:
            x1, _, _, y2 = self._draw_box(
                context, estimate.bbox, (1.0, 0.0, 1.0), dash=(12, 12)
            )
            context.move_to(x1, min(self.stream_height - 8, y2 + 24))
            context.show_text("estimate")

    def _draw_box(
        self,
        context,
        bbox: BoundingBox,
        color: Tuple[float, float, float],
        dash: Sequence[float] = (),
    ) -> BoundingBox:
        """
        Draw a box given in vision frame pixels, with a solid line if dash is
        empty. Returns the box in stream pixels.
        """
        scale_x = self.stream_width / self.vision_width
        scale_y = self.stream_height / self.vision_height

        x1, y1, x2, y2 = bbox
        scaled = BoundingBox(x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y)

        context.set_source_rgb(*color)
        context.set_dash(dash)
        context.rectangle(
            scaled.x1,
            scaled.y1,
            scaled.x2 - scaled.x1,
            scaled.y2 - scaled.y1,
        )
        context.stroke()

        return scaled

    # ---------------------------------------
    # Start / stop
    # ---------------------------------------

    def start(self) -> None:

        if self.pipeline is None:
            self.build()

        result = self.pipeline.set_state(Gst.State.PLAYING)

        if result == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("Could not start GStreamer pipeline")

        self.running = True

    def stop(self) -> None:

        self.running = False

        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)

    def run(self) -> None:

        self.start()

        bus = self.pipeline.get_bus()

        try:
            while self.running:

                message = bus.timed_pop_filtered(
                    100 * Gst.MSECOND,
                    Gst.MessageType.ERROR | Gst.MessageType.EOS
                )

                if message is None:
                    continue

                if message.type == Gst.MessageType.ERROR:
                    error, debug = message.parse_error()
                    print("GStreamer error:", error)
                    print("Debug:", debug)
                    break

                if message.type == Gst.MessageType.EOS:
                    break

        except KeyboardInterrupt:
            pass

        finally:
            self.stop()
