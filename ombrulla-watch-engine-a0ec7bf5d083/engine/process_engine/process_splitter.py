# Importing the Modules:
from engine.logger import WatchLogger
from .process_engine import ProcessEngine
from mqtt import MqttConnection
from config import *

# Importing the Packages:
import time
import psutil
import multiprocessing
from multiprocessing.synchronize import Event
from multiprocessing import Barrier, get_context


class Splitter:

    def __init__(self, active_processes: list, stop_signal: Event, capture: Event, live_snap: Event):
        self.frame_count = 0
        self.active_processes = active_processes
        self.stop_signal = stop_signal
        self.capture = capture
        self.live_snap = live_snap
        self.logger = WatchLogger.get_logger()  # Logging the Exceptions:
        self._log_active_python_processes()
        self.camera_process_map = {} 
        self.camera_process_status = {}
        
        

    # Function check the active python processes:
    def _log_active_python_processes(self):
        try:
            for proc in psutil.process_iter(['pid', 'name', 'username']):
                if 'python' in proc.info['name'].lower():
                    pass
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess) as e:
            self.logger.error(f"Error while logging active python processes: {e}")
            

    # Builds the status dictionary and logs any errors.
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
            self.logger.error(f"Error building status: {e}")
            return None

    # Connects to MQTT and logs any connection errors.
    def connect_mqtt(self):
        try:
            mqtt = MqttConnection(MQTT_BROKER, MQTT_PORT)
            mqtt.connect()
            return mqtt
        except Exception as e:
            self.logger.error(f"Error connecting to MQTT: {e}")
            return None

    # Main entry point for camera processing, split into smaller functions.
    def multi_inferencing(self, sources: list[dict], device_id, watch_id, request_id, stream, item_name):
        try:
            if not sources:
                self.logger.warning("No Sources defined.")
                return self.build_status(device_id, watch_id, request_id, "FAILED", "No camera sources provided.")
            self.stop_signal.clear()
            processes, camera_process_map = self._initialize_processes(sources, device_id, watch_id, request_id, stream, item_name)
            if not processes or not camera_process_map:
                return self.build_status(device_id, watch_id, request_id, "FAILED", "Warning: No camera streams were successfully started.")
            return self.build_status(device_id, watch_id, request_id, "STARTED"), processes, camera_process_map
        except Exception as e:
            self.logger.exception(f"Unexpected error in cam_processing_multi: {e}")
            return self.build_status(device_id, watch_id, request_id, "FAILED", str(e))

    
    # Initializes the processes for each camera and logs any issues.
    def _initialize_processes(self, sources, device_id, watch_id, request_id, stream, item_name):
        processes = []
        camera_process_map = {}
        number_source = len(sources)
        sync_barrier = get_context('spawn').Barrier(number_source)
        for idx, source in enumerate(sources):
            ack_id, camera_id, connection, slice_name = self._validate_source(source)
            if not camera_id or not connection or not slice_name:
                continue
            try:
                start_time = time.time()
                process = self._start_camera_process(device_id, connection, stream, request_id, watch_id, ack_id, idx, camera_id, item_name, slice_name, sync_barrier)
                self.logger.info(f"Started processing for camera {camera_id} (PID: {process.pid}) at {time.strftime('%Y-%m-%d %H:%M:%S')}.")
                self.active_processes.append(process.pid)
                processes.append(process)
                camera_process_map[process] = camera_id
            except Exception as e:
                self.logger.error(f"Error starting process for camera {camera_id}: {e}")
                return self.build_status(device_id, watch_id, request_id, "FAILED", f"Error starting process for camera {camera_id}: {e}")
        return processes, camera_process_map


    # Validates if a camera source has necessary fields.
    def _validate_source(self, source:dict):
        try:
            ack_id = source.get('ack_id')
            camera_id = source.get('source_id') 
            connection = source.get('connection') 
            slice_name = source.get('slice')
            if not camera_id or not connection:
                self.logger.error(f"Missing required fields for camera: {camera_id}")
            return ack_id, camera_id, connection, slice_name
        except Exception as e:
            self.logger.error(f"Error validating source: {e}")
            return None, None, None, None


    # Starts the camera processing in a new process and returns the process object.
    def _start_camera_process(self, device_id, connection, stream, request_id, watch_id, ack_id, idx, camera_id, item_name, slice_name, barrier):
        process = multiprocessing.Process(
            target=ProcessEngine.process_frames,
            name=f"Camera_Process_{connection}",
            args=(
                device_id, connection, stream, request_id, watch_id,
                ack_id, idx, camera_id, item_name, slice_name, barrier, self.stop_signal,
                self.live_snap, self.capture, self.logger
            )
        )
        process.start()
        return process
