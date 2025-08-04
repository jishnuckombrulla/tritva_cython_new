# Importing the Packages:
from engine.config import *
from engine.logger import WatchLogger
from engine.mqtt import MqttConnection
from engine.camera_itrator.baumer_yielder import NeoApiCameraYielder  # NeoApiCameraYielder as a specific yielder



# Importing the required libraries:
import os 
from queue import Queue
from datetime import datetime
from multiprocessing.synchronize import Event, Barrier


class process_camera:
    
    def __init__(self, stop_signal: Event, capture_flag: Event, barrier: Barrier):
        self.frame_count = 0
        self.mqtt = self.connect_mqtt()
        self.stop_signal = stop_signal
        self.capture_flag = capture_flag
        self.logger = WatchLogger.get_logger()
        self.started_status_sent = False
        self.drop_count = 0
        self.barrier = barrier
        self.frame_yielder = NeoApiCameraYielder(self.stop_signal)

    
    # Connect to the MQTT broker
    def connect_mqtt(self):
        try:
            mqtt = MqttConnection(MQTT_BROKER, MQTT_PORT)
            mqtt.connect()
            return mqtt
        except Exception as e:
            self.logger.error(f"Error connecting to MQTT: {e}")

    # Build a status message for the camera
    def build_status(self, device_id, watch_id, request_id, ack_id, status, message):
        return {
            "device_id": device_id,
            "watch_id": watch_id,
            "request_id": request_id,
            "ack_id": ack_id,
            "status": status,
            "message": message
        }


    # Publish a status message
    def publish_status(self, topic, status):
        try:
            self.mqtt.publish_message(topic, status)
        except Exception as e:
            self.logger.error(f"Error publishing status: {str(e)}")
    
    
    # Start the camera iterator
    def camera_iterator(self, connection_key: str, frame_queue: Queue, device_id: str, watch_id: str, request_id: str, ack_id: str):
        try:
            for frame in self.frame_yielder.yield_frames(connection_key):
                if not self.manage_frame_queue(frame, frame_queue):
                    continue
                # self.send_start_status(device_id, watch_id, request_id, ack_id)
                if self.capture_flag.is_set():
                    self.logger.info(f"Capture event set, releasing camera resources {os.getpid()}")
                    break
                self.send_health_check(device_id, ack_id)
        except Exception as e:
            status = self.build_status(device_id, watch_id, request_id, ack_id, "FAILED", str(e))
            self.publish_status(STATUS_TOPIC, status)
            
            
            
    # Put frame into the queue and manage dropped frames
    def manage_frame_queue(self, frame, frame_queue: Queue):
        try:
            frame_queue.put(frame, timeout=1)
            self.frame_count += 1
            return True
        except Exception:
            self.drop_count += 1
            self.logger.warning(f"Queue is full, dropping frame to avoid lag (Dropped {self.drop_count} times)")
            if self.drop_count >= 2:
                self.logger.error("Queue full 2 times consecutively. Stopping camera.")
                return False
            return True
    
    
    # Send the start status message
    def send_start_status(self, device_id, watch_id, request_id, ack_id):
        if self.frame_count == 10 and not self.started_status_sent:
            started_status = {
                "device_id": device_id,
                "watch_id": watch_id,
                "request_id": request_id,
                "ack_id": ack_id,
                "status": "STARTED"
            }
            try:
                self.publish_status(STATUS_TOPIC, started_status)
                self.started_status_sent = True  # Ensure "STARTED" message is only sent once
                self.logger.info(f"Sent 'STARTED' status for Camera {ack_id} on {os.getpid()}")
            except Exception as e:
                self.logger.error(f"Error publishing 'STARTED' status for device {device_id}: {str(e)}")
    
    
    # Send a health check message every 150 frames
    def send_health_check(self, device_id, ack_id):
        if self.frame_count % 150 == 0:
            health_message = {
                "device_id": device_id,
                "ack_id": ack_id,
                "type": "Camera",
                "timestamp": str(datetime.now().timestamp()),
                "status": "HEALTHY",
                "message": f"Camera is running on {os.getpid()}"
            }
            try:
                self.publish_status(HEALTH_TOPIC, health_message)
            except Exception as e:
                self.logger.error(f"Error publishing health check message for device {device_id}: {str(e)}")

