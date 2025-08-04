# Importing the Modules:
from config import MQTT_BROKER, MQTT_PORT, STATUS_TOPIC, DEVICE_ID, KEYS
from engine.process_engine.process_controller import FeedProcessing
from engine.vision_handler import VisionInput
from engine.logger import WatchLogger
from mqtt import MqttConnection



# Importing the Packages:
import os 
import json
import time 
from datetime import datetime
import threading
from multiprocessing.synchronize import Event



class WatchHandeler:

    def __init__(self, active_processes:list, active_threads:list, stop_signal:Event, capture_snap:Event, live_snap:Event):
        self.active_processes = active_processes
        self.active_thread = active_threads
        self.stop_signal = stop_signal 
        self.capture_snap = capture_snap 
        self.live_snap = live_snap 
        self.logger = WatchLogger.get_logger()
        self.mqtt = self.connect_mqtt()
        self.vision_handler = VisionInput()
        self.feeds = FeedProcessing(self.mqtt, self.active_processes, self.active_thread, self.stop_signal, self.capture_snap, self.live_snap)


 ################################### Connect MQTT############################################ 
 #            
    # Function to connect:
    def connect_mqtt(self):
        try:
            self.mqtt = MqttConnection(MQTT_BROKER, MQTT_PORT)
            self.mqtt.connect()
            return self.mqtt
        except Exception as e:
            self.logger.error(f"Error connecting to MQTT: {e}")
    
    # Function to handle payloads:
    def handle_payload(self, payload: dict):
        try:
            # Load and check the payload
            payload_dict:dict = json.loads(payload)
            status, checked_payload = self.check_keys(payload_dict)
            # If the payload passes the key check, process it
            if checked_payload is not None:
                process_status = self.process_payload(checked_payload)
                self.mqtt.publish_message(STATUS_TOPIC, process_status)
            else:
                self.mqtt.publish_message(STATUS_TOPIC, status)
        except Exception as e:
            error_status = self.feeds.build_status(
                deviceid=payload_dict.get('deviceid'),
                watch_id=payload_dict.get('watch_id'),
                request_id=payload_dict.get('request_id'),
                status="FAILED",
                reason=str(e)
            )
            self.logger.error(error_status)
            self.mqtt.publish_message(STATUS_TOPIC, error_status)

#####################################################################################################################################################

    # Function to check:
    def check_keys(self, payloads: dict):
        try:
            if payloads.get("model_use") == 'NO':
                return self.vision_handler._handle_vision_stream(payloads)
            # Handle STOP action early
            if self._is_stop_action(payloads):
                return self._watch_stop(payloads)
            # Check for missing or empty fields
            key_status = self._validate_keys(payloads)
            if key_status:
                return key_status, None
            # Extract remaining values and return success
            payloads = self._extract_payload_values(payloads)
            if payloads:
                return None, payloads
            return None, None
        except Exception as e:
            self.logger.error(f"Error checking keys: {e}")
            return self._handle_exception(payloads, e), None


    # Function to check the deviceid:
    def _check_device_id(self, deviceid, payloads:dict):
        try:
            """Check if the deviceid is valid."""
            if deviceid != DEVICE_ID:
                self.logger.error(f"Invalid deviceid: {deviceid}")
                return self.feeds.build_status(
                    deviceid=deviceid,
                    watch_id=payloads.get("watch_id"),
                    request_id=payloads.get("request_id"),
                    status="FAILED",
                    reason=f"Invalid deviceid: {deviceid}."
                )
            return None
        except Exception as e:
            self.logger.error(f"Error checking deviceid: {e}")
            return self._handle_exception(payloads, e), None


    # Function to check the stop_action:
    def _is_stop_action(self, payloads:dict):
        try:
            return payloads.get("action") == "STOP"
        except Exception as e:
            self.logger.error(f"Error checking stop action: {e}")


    # Handle the STOP action and return the appropriate status.
    def _watch_stop(self, payloads:dict):
        try:
            self.feeds.stop_inferencing()
            return self.feeds.build_status(
                deviceid=payloads.get("deviceid"),
                watch_id=payloads.get("watch_id"),
                request_id=payloads.get("request_id"),
                status="STOPPED",
                reason="Watch stopped successfully."
            ), None
        except Exception as e:
            self.logger.error(f"Error handling stop action: {e}")
            return self._handle_exception(payloads, e), None


    # Function to validate the keys:
    def _validate_keys(self, payloads:dict):
        try:
            """Check for missing or empty keys in the payload."""
            # Skip 'item_master' check if action is 'CAPTURE'
            required_keys =  KEYS
            missing_keys = required_keys - payloads.keys()
            if missing_keys :
                reason = []
                if missing_keys:
                    reason.append(f"Missing keys: {', '.join(missing_keys)}")
                return self.feeds.build_status(
                    deviceid=payloads.get("deviceid"),
                    watch_id=payloads.get("watch_id"),
                    request_id=payloads.get("request_id"),
                    status="FAILED",
                    reason="; ".join(reason)
                )
            return None
        except Exception as e:
            self.logger.error(f"Error validating keys: {e}")
            return self._handle_exception(payloads, e), None

    
    # Function to extract the payloads:
    def _extract_payload_values(self, payloads:dict):
        try:
            item_name = None
            item_master = payloads.get("item_master")
            if isinstance(item_master, dict):
                item_data:dict = item_master.get("item_data", {})
                item_name = item_data.get("item_name")
            elif isinstance(item_master, list) and len(item_master) > 0:
                self.logger.warning("item_master is a non-empty list. Check data format.")
            # extract:
            extracted = {
                "deviceid": payloads.get("deviceid"),
                "watch_id": payloads.get("watch_id"),
                "action": payloads.get("action"),
                "request_id": payloads.get("request_id"),
                "source_type": payloads.get("source_type"),
                "stream": payloads.get("stream"),
                "sources": payloads.get("source"),
                "model_use": payloads.get("model_use"),
            }
            if item_name:
                extracted["item_name"] = item_name
            return extracted
        except Exception as e:
            self.logger.error(f"Error extracting payload values: {e}")


    # Function to do the exception
    def _handle_exception(self, payloads:dict, exception):
        try:
            """Handle any exceptions and return a failure status."""
            return self.feeds.build_status(
                deviceid=payloads.get("deviceid"),
                watch_id=payloads.get("watch_id"),
                request_id=payloads.get("request_id"),
                status="FAILED",
                reason=str(exception)
            )
        except Exception as e:
            self.logger.error(f"Error handling exception: {e}")


#################################################################### Function to Start Capturing ##########################################

    # Function to split the payloads and do functions:
    def process_payload(self, payload: dict):
        deviceid = payload.get('deviceid')
        watch_id = payload.get('watch_id')
        request_id = payload.get('request_id')
        action = payload.get('action')
        sources = payload.get('sources')
        sources_type = payload.get('source_type')
        stream = payload.get('stream')
        item_name = payload.get('item_name')
        try:
            # Validate required fields
            if deviceid is None or watch_id is None or request_id is None or action is None:
                self.logger.error(f"Missing required fields in payload: {payload}")
                return self.handle_invalid_action(deviceid, watch_id, request_id)
            # Handling the Actions:
            action_performed = False  # Flag to track if an action is performed
            if action == 'START':
                self.logger.info(f"Starting stream for device {deviceid}, watch {watch_id}, request {request_id}, process_id {os.getpid()}")
                if stream == 'continuous':
                    action_performed = True
                    return self.handle_start_action(deviceid, watch_id, request_id, sources, sources_type, stream, item_name)
                elif stream == 'capture':
                    action_performed = True
                    return self.handle_start_action(deviceid, watch_id, request_id, sources, sources_type, stream, item_name)
            elif action == 'CAPTURE':
                if stream == 'continuous':
                    action_performed = True
                    return self.handle_live_capture_action(deviceid, watch_id, request_id)
                elif stream == 'capture':
                    action_performed = True
                    return self.handle_capture_action(deviceid, watch_id, request_id)
            elif action == 'STOP':
                self.logger.info(f"Stopping stream for device {deviceid}, watch {watch_id}, request {request_id}, process_id {os.getpid()}")
                action_performed = True
                return self.handle_stop_action(deviceid, watch_id, request_id)
            # If no action was performed, log it
            if not action_performed:
                self.logger.warning(f"No action performed for payload: {payload}")
            # Handle invalid action
            self.logger.error(f"Invalid action '{action}' received for device {deviceid}, watch {watch_id}, request {request_id}")
            return self.handle_invalid_action(deviceid, watch_id, request_id)
        except Exception as e:
            self.logger.error(f"Error processing payload: {e}")
            return self.feeds.build_status(deviceid, watch_id, request_id, "FAILED", reason=str(e))




######################################################### Helper Functions to Handle #################################################


    # Function to Handle Start Actions:
    def handle_start_action(self, deviceid, watch_id, request_id, sources, sources_type, stream, item_name):
        try:
            if sources_type == 'camera':
                status = self.feeds.cam_processing(sources, deviceid, watch_id, request_id, stream, item_name)
            elif sources_type == 'upload':
                status = self.feeds.process_upload_images(sources)
            elif sources_type == 'file':
                status = self.feeds.process_upload_files(sources, request_id, watch_id, '1001')
            else:
                status, result = "FAILED", {"reason": "Invalid source type"}
            if status == "FAILED":
                self.feeds.stop_inferencing()
                return self.feeds.build_status(deviceid, watch_id, request_id, status, result["reason"])
            else:
                return
        except Exception as e:
            self.logger.error(f"Error handling start action: {e}")
            return self.feeds.build_status(deviceid, watch_id, request_id, status="FAILED", reason=str(e))
    

    # Function to handle Capture Action:
    def handle_capture_action(self, deviceid, watch_id, request_id):
        try:
            self.capture_snap.set()
            self.start_health_updates(deviceid)
            self.start_stop_monitoring(deviceid, watch_id, request_id)
            self.logger.info(f"Capture Action set for device {deviceid}, watch {watch_id}, request {request_id}")
        except Exception as e:
            self.logger.error(f"Error handling capture action: {e}")
            return self.feeds.build_status(deviceid, watch_id, request_id, "FAILED", str(e))
    
    
    # Function to handle Capture Action:
    def handle_live_capture_action(self, deviceid, watch_id, request_id):
        try:
            self.live_snap.set()
            return self.feeds.build_status(deviceid, watch_id, request_id, "CAPTURED", reason="")
        except Exception as e:
            self.logger.error(f"Error handling capture action: {e}")
            return self.feeds.build_status(deviceid, watch_id, request_id, "FAILED", str(e))

    # Function to Stop the ACtions:
    def handle_stop_action(self, deviceid, watch_id, request_id):
        try:
            self.feeds.stop_inferencing()
            self.logger.info(f"Stopping stream for device {deviceid}, watch {watch_id}, request {request_id}")
            return self.feeds.build_status(deviceid=deviceid, watch_id=watch_id, request_id=request_id, status="STOPPED", reason='')
        except Exception as e:
            self.logger.error(f"Error handling stop action: {e}")
    
    
    # Function to stop after publishing
    def stop_after_publishing(self, deviceid, watch_id, request_id):
        try:
            # Continuously check if the stop signal is set
            while not self.stop_signal.is_set():
                time.sleep(0.1)  # Small sleep interval to avoid busy-waiting
            self.feeds.stop_inferencing()
            self.mqtt.publish_message(f"{STATUS_TOPIC}/{watch_id}", self.feeds.build_status(deviceid, watch_id, request_id, "STOPPED", reason=''))
            self.mqtt.publish_message(STATUS_TOPIC, self.feeds.build_status(deviceid, watch_id, request_id, "STOPPED", reason=''))
            self.logger.info(f"STOPPED after Publishing the data")
        except Exception as e:
            self.logger.error(f"Error handling stop action: {e}")


    # Function to Handle Invalide Action:
    def handle_invalid_action(self, deviceid, watch_id, request_id):
        try:
            return self.feeds.build_status(deviceid, watch_id, request_id, "FAILED", "No valid action found")
        except Exception as e:
            self.logger.error(f"Error handling invalid action: {e}")
            
            
    # Function to start sending health updates every 5 seconds
    def start_health_updates(self, deviceid):
        def send_health_update():
            # Build health message
            health_message = {
                "deviceid": deviceid,
                "type":"System",
                "timestamp": str(datetime.now().timestamp()),
                "status": "healthy",
            }
            # Publish health message
            try:
                self.mqtt.publish_message("HEALTH_TOPIC", health_message)
            except Exception as e:
                self.logger.error(f"Error publishing health message: {e}")
            # Wait 5 seconds before the next health message
            time.sleep(5)
        # Start health update loop in a separate thread
        health_thread = threading.Thread(target=send_health_update, daemon=True)
        health_thread.start()
        
        
    # Method to start stop_after_publishing in a separate thread
    def start_stop_monitoring(self, deviceid, watch_id, request_id):
        stop_thread = threading.Thread(
            target=self.stop_after_publishing, 
            args=(deviceid, watch_id, request_id)
        )
        stop_thread.daemon = True 
        stop_thread.start()