# Function to Import the Moduels:
from config import STREAM_TOPIC, VISION_CAPTURE, MQTT_BROKER, MQTT_PORT, MODEL_STATUS_TOPIC, RESULT_TOPIC
from engine.logger import WatchLogger
from mqtt import MqttConnection
# from engine.camera_itrator.mvc_yielder import MVCHandler
from engine.camera_itrator.opencv_yielder import OpenCVCameraYielder
from engine.camera_itrator.baumer_yielder import NeoApiCameraYielder




# Importing the Packages:

import os
import base64
import threading
import cv2 as cv
import requests
import zipfile
import shutil
import multiprocessing




class VisionInput:


    def __init__(self ) -> None:
        self.logger = WatchLogger.get_logger()
        self.vision_snap = multiprocessing.Event()
        self.vision_stop = multiprocessing.Event()
        self.mqtt = self.connect_mqtt()
        self.streaming_thread = None
        self.cams = NeoApiCameraYielder(self.vision_stop)

    

    # Function to connect:
    def connect_mqtt(self):
        try:
            self.mqtt = MqttConnection(MQTT_BROKER, MQTT_PORT)
            self.mqtt.connect()
            return self.mqtt
        except Exception as e:
            self.logger.error(f"Error connecting to MQTT: {e}")


    # Function to build the Status:
    def build_status(self, device_id, watch_id, request_id, status, reason=None):
        try:
            status_dict = {
                "device_id": device_id,
                "watch_id": watch_id,
                "request_id": request_id,
                "status": status
            }
            if reason:
                status_dict["reason"] = reason
            return status_dict
        except Exception as e:
            self.logger.error(f"Error in build_status: {e}")
            raise
    

    # Function to handle the STOP:
    def _vision_stop(self, payloads):
        """Handle the STOP action and return the appropriate status."""
        # Check if vision_stop is already set, and only proceed if the streaming thread is still running
        if not self.vision_stop.is_set():
            # Safely stop the streaming thread if it's alive
            if self.streaming_thread is not None and self.streaming_thread.is_alive():
                self.vision_stop.set()  # Set the flag to stop the thread
                self.streaming_thread.join()  # Wait for the thread to terminate
            else:
                # If the thread is None or not alive, reset the event flag and ensure proper cleanup
                self.vision_stop.clear()
        # Clear the streaming thread
        self.streaming_thread = None
        # Build and return the STOPPED status
        return self.build_status(
            device_id=payloads.get("device_id"),
            watch_id=payloads.get("watch_id"),
            request_id=payloads.get("request_id"),
            status="STOPPED"
        ), None

    # Function to download and save the data:
    def _handle_vision_data(self, payload, storage_folder="storage"):
        try:
            # First send ACKNOWLEDGED status when zip URL is received
            ack_status = self.build_status(
                device_id=payload.get("device_id"),
                watch_id=payload.get("watch_id"),
                request_id=payload.get("request_id"),
                status="ACKNOWLEDGED"
            )
            self.mqtt.publish_message(MODEL_STATUS_TOPIC, ack_status)
            self.logger.info("Vision data request acknowledged")
            # Extract path and name from the payload
            zip_url = payload['source']['path']
            save_name = payload['item_master']['name']
            # Define file paths
            zip_filename = os.path.join(storage_folder, 'temp_zipfile.zip')
            # Ensure storage folder exists
            os.makedirs(storage_folder, exist_ok=True)
            # Download the zip file
            response = requests.get(zip_url, stream=True)
            if not response.ok:
                raise Exception(f"Failed to download zip file. Status code: {response.status_code}")
            with open(zip_filename, 'wb') as zip_file:
                shutil.copyfileobj(response.raw, zip_file)
            # Verify if it's a valid zip file
            if not zipfile.is_zipfile(zip_filename):
                raise Exception("Downloaded file is not a valid ZIP file")
            # Extract the zip file
            with zipfile.ZipFile(zip_filename, 'r') as zip_ref:
                extracted_files = zip_ref.namelist()
                if not extracted_files:
                    raise Exception("ZIP file is empty")
                # Create the folder with the name from item_master (e.g., save_name)
                item_master_folder = os.path.join(storage_folder, save_name)
                os.makedirs(item_master_folder, exist_ok=True)
                # Extract all files and folders into the item_master folder
                for file in extracted_files:
                    # Construct the full extraction path inside item_master_folder
                    extracted_path = os.path.join(item_master_folder, file)
                    # Extract the file/folder
                    zip_ref.extract(file, item_master_folder)
                    # If it's a folder, make sure its directory exists
                    if os.path.isdir(extracted_path):
                        os.makedirs(extracted_path, exist_ok=True)
            self.logger.info(f"All contents extracted into folder: {item_master_folder}")
            # Clean up the temporary zip file
            os.remove(zip_filename)
            # Return final UPDATED status
            updated_status = self.build_status(
                device_id=payload.get("device_id"),
                watch_id=payload.get("watch_id"),
                request_id=payload.get("request_id"),
                status="UPDATED"
            )
            self.mqtt.publish_message(MODEL_STATUS_TOPIC, updated_status)
            return updated_status, None
        except Exception as e:
            self.logger.error(f"Error in handle_vision_data: {str(e)}", exc_info=True)
            # Send FAILED status with error reason
            failed_status = self.build_status(
                device_id=payload.get("device_id"),
                watch_id=payload.get("watch_id"),
                request_id=payload.get("request_id"),
                status="FAILED",
                reason=str(e)
            )
            self.mqtt.publish_message(MODEL_STATUS_TOPIC, failed_status)
            return failed_status, None


    # Function to Handle Vision Stream:
    def _handle_vision_stream(self, payloads:dict):
        sources = payloads.get("source")
        watch_id = payloads.get("watch_id")
        request_id=payloads.get("request_id")
        source_type = payloads.get("source_type")
        self.logger.info(f"source_type{source_type}")
        # Handle the case where no sources are provided:
        if not sources:
            return self.build_status(
                device_id=payloads.get("device_id"),
                watch_id=watch_id,
                request_id=payloads.get("request_id"),
                status="FAILED",
                reason="No source available for streaming."
            ), None
        
        # Function to get the annotated data from the Vision Module:
        if source_type == "file":
            return self._handle_vision_data(payloads)
        
        # Check for the Action:
        action = payloads.get("action")
        if action == "CAPTURE":
            self.vision_snap.set()  # Trigger snapshot capture
            self.capture_watch_id = watch_id
            self.request_id = request_id

        # Function to Start:   
        elif action == "START":
            # Start streaming if the thread is not already alive
            if self.streaming_thread is None or not self.streaming_thread.is_alive():
                self.streaming_thread = threading.Thread(
                    target=self.capture_and_publish_frames, args=(sources, payloads), daemon=True
                )
                self.streaming_thread.start()
            return self.build_status(
                device_id=payloads.get("device_id"),
                watch_id=watch_id,
                request_id=payloads.get("request_id"),
                status="STREAMING"
            ), None
        elif action == "STOP":
            self._vision_stop(payloads)
            return self.build_status(
                device_id=payloads.get("device_id"),
                watch_id=watch_id,
                request_id=payloads.get("request_id"),
                status="STOPPED"
            ), None
        # Handle invalid actions
        return self.build_status(
            device_id=payloads.get("device_id"),
            watch_id=watch_id,
            request_id=payloads.get("request_id"),
            status="FAILED",
            reason="Invalid action for streaming."
        ), None



    # Function to capture and publish frame:
    def capture_and_publish_frames(self, camera_info_list: list, payloads: dict):
        try:
            for camera_info in camera_info_list:
                camera_id = camera_info.get("connection")
                if not camera_id:
                    self.logger.error(f"Skipping invalid camera entry: {camera_info}")
                    continue
                try:
                    while not self.vision_stop.is_set():
                        for frame in self.cams.yield_frames(camera_id):
                            ret, buffer = cv.imencode('.jpg', frame)
                            bytes_data = buffer.tobytes()
                            if not ret:
                                self.logger.error(f"Failed to encode frame to JPEG: {camera_id}")
                                break
                            shape = frame.shape[:2]
                            source = payloads.get('source')
                            self._publish_message(STREAM_TOPIC + "/"+ source[0]["source_id"], bytes_data, is_json = True)
                            if self.vision_snap.is_set():
                                framebase64 = base64.b64encode(buffer).decode('utf-8')
                                snap_data = {
                                    "result_type": "CAPTURED",
                                    'width': shape[1],
                                    'height': shape[0],
                                    "watch_id": self.capture_watch_id,
                                    "request_id": self.request_id,
                                    "image": framebase64,
                                }
                                self._publish_message(RESULT_TOPIC, snap_data, error_message=None)
                                self.logger.info(f"Snapshot captured and published for watch_id: {self.capture_watch_id}")
                                self.vision_snap.clear()  # Reset the snap event
                            # Publish streaming frame
                finally:
                    self.vision_stop.clear()
                    self.logger.info("Streaming stopped.")
        except Exception as e:
            self.logger.error(f"Error in capturing and publishing frames: {e}")



    
    # Function to do the Publishing:
    def _publish_message(self, topic, data, error_message=None, is_json= None):
        """Helper function to publish message and handle exceptions."""
        try:
            if is_json:
                self.mqtt.client.publish(topic, data, 1)
            else:
                self.mqtt.publish_message(topic, data)
        except Exception as e:
            self.logger.error(f"{error_message}: {e}")
