
import gi
import cv2
import numpy as np
import queue
import threading
import time

gi.require_version("Gst", "1.0")
gi.require_version("GstVideo", "1.0")

from gi.repository import Gst, GstVideo


# Camera settings used to record the training data. 
TRAINING_CAMERA_PROPS = (
    'exposuretimerange="4000000 4000000" '  # fixed 4 ms shutter (ns)
    'gainrange="1.0 16.0" '
    'ispdigitalgainrange="1 1" '
    "aeantibanding=0 "
    "wbmode=1 "
    "saturation=0.90"
)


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
        host="192.168.1.100",
        port=5000,
        sensor_id=0,
        width=1920,
        height=1080,
        fps=30,
        vision_width=224,
        vision_height=128,
        stream_width=1280,
        stream_height=720,
        camera_props=TRAINING_CAMERA_PROPS,
    ):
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
        self.frame_queue = queue.Queue(maxsize=1)

        # Latest detections shared with the video overlay
        self.detection_lock = threading.Lock()
        self.latest_detections = []
        self.detection_timestamp = 0

        self.frame_id = 0
        self.running = False
        self.pipeline = None

    def build(self):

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

    def on_new_sample(self, sink):

        # take the waiting frame from the appsink
        sample = sink.emit("pull-sample")

        if sample is None:
            return Gst.FlowReturn.ERROR

        buffer = sample.get_buffer()
        caps = sample.get_caps()

        info = GstVideo.VideoInfo.new_from_caps(caps)

        # get access to the memory: The memory belongs to GStreamer, so you have to map it before reading
        success, map_info = buffer.map(Gst.MapFlags.READ)

        if not success:
            return Gst.FlowReturn.ERROR

        try:
            stride = info.stride[0]
            offset = info.offset[0]

            # turn the raw bytes onto an numpy array
            frame = np.ndarray(
                shape=(self.vision_height, self.vision_width, 3),
                dtype=np.uint8,
                buffer=map_info.data,
                offset=offset,
                strides=(stride, 3, 1),
            ).copy()

        finally:
            buffer.unmap(map_info)

        self.frame_id += 1

        frame_data = {
            "frame_id": self.frame_id,
            "timestamp": time.monotonic(),
            "frame": frame,
        }

        # Keep only the newest frame.
        # send the frames to the queue that will be processed by the vision
        try:
            self.frame_queue.put_nowait(frame_data)
        except queue.Full:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass

            try:
                self.frame_queue.put_nowait(frame_data)
            except queue.Full:
                pass

        return Gst.FlowReturn.OK

    # ---------------------------------------
    # Called by QR/CNN detection worker
    # ---------------------------------------

    # Will be used by the streaming branch to draw the detections overlays
    def update_detections(self, detections, timestamp=None):

        with self.detection_lock:
            self.latest_detections = detections
            self.detection_timestamp = (
                timestamp if timestamp is not None
                else time.monotonic()
            )

    # ---------------------------------------
    # Branch 2: Draw latest detections
    # ---------------------------------------

    def on_draw_overlay(self, overlay, context, timestamp, duration):

        with self.detection_lock:
            detections = list(self.latest_detections)
            detection_timestamp = self.detection_timestamp

        # Don't display old detections.
        if time.monotonic() - detection_timestamp > 0.5:
            return

        scale_x = self.stream_width / self.vision_width
        scale_y = self.stream_height / self.vision_height

        context.set_line_width(3)
        context.select_font_face("Sans")
        context.set_font_size(22)

        for detection in detections:

            x1, y1, x2, y2 = detection["bbox"]

            x1 *= scale_x
            x2 *= scale_x
            y1 *= scale_y
            y2 *= scale_y

            label = detection.get("label", "object")
            confidence = detection.get("confidence")

            # Bounding box
            context.set_source_rgb(0.0, 1.0, 0.0)
            context.rectangle(
                x1,
                y1,
                x2 - x1,
                y2 - y1
            )
            context.stroke()

            # Label
            if confidence is not None:
                text = f"{label} {confidence:.2f}"
            else:
                text = label

            context.move_to(x1, max(20, y1 - 8))
            context.show_text(text)

    # ---------------------------------------
    # Start / stop
    # ---------------------------------------

    def start(self):

        if self.pipeline is None:
            self.build()

        result = self.pipeline.set_state(Gst.State.PLAYING)

        if result == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("Could not start GStreamer pipeline")

        self.running = True

    def stop(self):

        self.running = False

        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)

    def run(self):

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
