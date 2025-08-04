# Importing the modues:
from engine.logger import WatchLogger
from engine.mqtt import MqttConnection
from .process_cameras import process_camera
from .result_publisher import ResultPublisher
from config import MQTT_BROKER, MQTT_PORT, STREAM_TOPIC



# Importing the Packages:
import cv2
import base64
import threading
import numpy as np
from queue import Queue
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.synchronize import Event, Barrier


class ProcessEngine:
    def __init__(self, stop_signal: Event, live_snap: Event, capture: Event, barrier: Barrier):
        self.stop_signal = stop_signal
        self.live_snap = live_snap
        self.capture = capture
        self.barrier = barrier

        self.logger = WatchLogger.get_logger()  # Initialize logger
        self.mqtt = self.connect_mqtt()
        self.publisher = None
        self.active_threads = []
        self.missing_frame_count = 0

        # Initialize thread-safe camera handler
        self.camera_handler = process_camera(stop_signal, capture, barrier)

    def connect_mqtt(self):
        """Establish an MQTT connection."""
        try:
            mqtt = MqttConnection(MQTT_BROKER, MQTT_PORT)
            mqtt.connect()
            return mqtt
        except Exception as e:
            self.logger.error(f"Error connecting to MQTT: {e}")
            return None

    def build_status(self, device_id, watch_id, request_id, ack_id, status, message):
        """Build status for MQTT messages."""
        return {
            "device_id": device_id,
            "watch_id": watch_id,
            "request_id": request_id,
            "ack_id": ack_id,
            "status": status,
            "message": message
        }

    def _initialize_mqtt_and_publisher(self, device_id, watch_id, request_id, item_name, slice_name):
        """Initialize MQTT and the result publisher."""
        try:
            self.mqtt = self.connect_mqtt()
            self.publisher = ResultPublisher(self.mqtt, watch_id, item_name, self.stop_signal)
            return True
        except Exception as e:
            self.logger.error(f"Failed to initialize MQTT or Publisher: {str(e)}")
            self._report_failure(device_id, watch_id, request_id, f"Initialization failed: {str(e)}")
            return False


    def process_frames(self, device_id, connection_key, stream, request_id, watch_id, ack_id, thread_id, camera_id, item_name, slice_name):
        """Main frame processing loop."""
        frame_queue = Queue(maxsize=20)  # Optimized queue size
        try:
            # Initialize and start frame capture
            capture_thread = threading.Thread(target=self.camera_handler.camera_iterator,
                                              args=(connection_key, frame_queue, device_id, watch_id, request_id, ack_id),
                                              daemon=True)
            capture_thread.start()

            # Initialize MQTT and result publisher
            if not self._initialize_mqtt_and_publisher(device_id, watch_id, request_id, item_name, slice_name):
                return

            # Process and publish frames
            self._process_and_publish_frames(frame_queue, stream, request_id, watch_id, ack_id, thread_id, camera_id, slice_name)
            capture_thread.join()  # Ensure the capture thread completes
        except Exception as e:
            self.logger.error(f"Error in process_frames: {str(e)}")


    def _process_and_publish_frames(self, frame_queue, stream, request_id, watch_id, ack_id, thread_id, camera_id, slice_name):
        """Process frames and publish results."""
        fr_id = 0
        processing_futures = []

        with ThreadPoolExecutor(max_workers=4) as executor:
            while not self.stop_signal.is_set() or not frame_queue.empty():
                frame = self._get_frame_from_queue(frame_queue)
                if frame is None:
                    continue

                image_byte = self._convert_frame_to_bytes(frame)
                if image_byte is None:
                    continue

                try:
                    self.publish_frames(frame, image_byte, request_id, watch_id, ack_id, camera_id)
                    if stream == 'continuous':
                        self._handle_continuous_stream(executor, fr_id, frame, image_byte, request_id, watch_id, ack_id, camera_id, thread_id, processing_futures)
                    elif stream == 'capture':
                        self._handle_capture_stream(executor, fr_id, frame, image_byte, request_id, watch_id, ack_id, camera_id, slice_name, processing_futures)
                except Exception as e:
                    self.logger.error(f"Error in frame processing: {str(e)}")
                fr_id += 1

        # Wait for all processing futures to complete
        self._wait_for_futures(processing_futures)

    def _get_frame_from_queue(self, frame_queue):
        """Retrieve a frame from the queue."""
        try:
            frame = frame_queue.get(timeout=1)
            self.missing_frame_count = 0
            return frame
        except Exception:
            self.missing_frame_count += 1
            if self.missing_frame_count >= 20:
                self.logger.warning("20 consecutive frames missing from queue.")
                self.missing_frame_count = 0
            return None

    def _convert_frame_to_bytes(self, frame):
        """Convert a frame to a base64-encoded byte string."""
        try:
            _, encoded_image = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 30])
            return base64.b64encode(encoded_image.tobytes()).decode('utf-8')
        except cv2.error as e:
            self.logger.error(f"Error encoding image: {str(e)}")
            return None

    def publish_frames(self, frame, img_byte, request_id, watch_id, ack_id, camera_id):
        """Publish raw frame data."""
        try:
            shape = {"width": frame.shape[1], "height": frame.shape[0]}
            stream_result = {
                "result_type": "Predefined types",
                "request_id": request_id,
                "watch_id": watch_id,
                "image": img_byte,
                "result": [{"shape": shape, "ack_id": ack_id, "payload": ""}]
            }
            self.mqtt.publish_message(f"{STREAM_TOPIC}/{watch_id}/{camera_id}", stream_result)
        except Exception as e:
            self.logger.error(f"Error publishing frame: {str(e)}")

    def _wait_for_futures(self, processing_futures):
        """Wait for all processing futures to complete."""
        for future in processing_futures:
            try:
                future.result()
            except Exception as e:
                self.logger.error(f"Error in processing future: {str(e)}")
                
    # Function to do the Failure Report:
    def _report_failure(self, device_id, watch_id, request_id, reason):
        self.logger.error(reason)
        return self.build_status(device_id=device_id, 
                                 watch_id=watch_id, 
                                 request_id=request_id, 
                                 status="FAILED", 
                                 message=reason)
