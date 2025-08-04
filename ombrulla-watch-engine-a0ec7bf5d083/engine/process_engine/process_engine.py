
# Importing the Modules:
from engine.config import *
from engine.mqtt import MqttConnection
from engine.logger import WatchLogger
from engine.camera_itrator.parent_yielder import FrameYielder
from engine.process_engine.result_publisher import ResultPublisher

# Internal Packages:
from .process_cameras import process_camera


# Function to Import the Packages:
import os
import cv2
import base64
import logging
import threading
import numpy as np
from queue import Queue
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.synchronize import Event, Barrier
import time

class ProcessEngine:
    
    def __init__(self, stop_signal:Event, live_snap:Event, capture:Event, barrier:Barrier):
        self.stop_signal = stop_signal
        self.live_snap = live_snap
        self.capture = capture
        self.barrier = barrier
        self.active_threads = []
        self.publisher = None
        self.active_processes = []
        self.missing_frame_count = 0
        self.camera_handler = process_camera(stop_signal, capture, barrier)
        self.logger = WatchLogger.get_logger()  # Initialize logger
        self.mqtt = self.connect_mqtt()
    
    
    # Function to build status:
    def build_status(self, device_id, watch_id, request_id, ack_id, status, message=None):
        return {
            "device_id": device_id,
            "watch_id": watch_id,
            "request_id": request_id,
            "ack_id": ack_id,
            "status": status,
            "message": message if message else None
        }
        
    
    # Function to connect:
    def connect_mqtt(self):
        try:
            mqtt = MqttConnection(MQTT_BROKER, MQTT_PORT)
            mqtt.connect()
            return mqtt
        except Exception as e:
            self.logger.error(f"Error connecting to MQTT: {e}")

        
    # Main Function to do processing in multiple processes::
    @staticmethod
    def process_frames(device_id: str, connection_key: str, stream: str,
                    request_id: str, watch_id: str, ack_id: str, thread_id: str,
                    camera_id: str, item_name: str, slice_name: str, barrier:Barrier, stop_signal: Event, 
                    live_snap: Event, capture: Event, logger: logging):
        capture_processes = []
        frame_queue = Queue(maxsize=10)
        try:
            engine = ProcessEngine(stop_signal, live_snap, capture, barrier)
            if not engine._start_capture_process(connection_key, frame_queue, device_id, watch_id, request_id, ack_id, capture_processes):
                logger.error(f"Failed to start capture process for device_id: {device_id}, watch_id: {watch_id}")
                return
            
            # Initialize models in a separate thread
            threading.Thread(target=engine._initialize_mqtt_and_publisher,
                             args=(device_id, watch_id, request_id, item_name, slice_name, ack_id), daemon=True).start()
            
            engine._process_and_publish_frames(frame_queue, stream, request_id, watch_id, ack_id, thread_id, camera_id, slice_name)
        except Exception as e:
            error_message = f"Error in process_frames for device_id: {device_id}, watch_id: {watch_id} - {str(e)}"
            logger.error(error_message)


    # Function to do the Initilisation:
    def _initialize_mqtt_and_publisher(self, device_id:str, watch_id:str, request_id:str, item_name:str, slice_name:str, ack_id:str):
        try:
            self.mqtt = self.connect_mqtt()
            self.publisher = ResultPublisher(self.mqtt, watch_id, item_name, self.stop_signal)
        except Exception as e:
            self.logger.error(f"Failed to create ResultPublisher or Connect MQTT: {str(e)}")
            self._report_failure(device_id, watch_id, request_id, f"Failed to create ResultPublisher: {str(e)}")
            return False
        self.mqtt.publish_message(STATUS_TOPIC, self.build_status(device_id, watch_id, request_id, ack_id, "STARTED"))
        self.logger.info(f"Sent 'STARTED' status for Camera {ack_id} on {os.getpid()}")
        return True
    
    # Function to start the capture:
    def _start_capture_process(self, connection_key:str|int, frame_queue:Queue, device_id:str, watch_id:str, request_id:str, ack_id:str, capture_processes:list):
        start_time = time.time()
        capture_process = threading.Thread(target=self.camera_handler.camera_iterator, args=(connection_key, frame_queue, device_id, watch_id, request_id, ack_id))
        try:
            capture_process.start()
            self.logger.info(f"Capture process started for {connection_key} on {os.getpid()}")
        except Exception as e:
            self.logger.error(f"Error starting process for capture {connection_key}: {str(e)}")
            self._report_failure(device_id, watch_id, request_id, f"Error Starting the process for the capture {connection_key}: {str(e)}")
            return False
        capture_processes.append(capture_process)
        self.active_threads.append(capture_process.ident)
        return True
    
    
    
    # Processes frames and publishes them to appropriate streams.
    def _process_and_publish_frames(self, frame_queue:Queue, stream:str, request_id:str, watch_id:str, ack_id:str, thread_id:str, camera_id:str, slice_name:str):
        fr_id = 0
        processing_futures = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            try:
                while not self.stop_signal.is_set() or not frame_queue.empty():
                    frame = self._get_frame_from_queue(frame_queue)
                    if frame is None:
                        continue
                    image_byte = self._convert_frame_to_bytes(frame)
                    if image_byte is None:
                        continue
                    
                    # Stream the frame as soo as frame is availble:
                    try:                       
                        if fr_id % 100 == 0:
                            print(f"Process ID at frame {fr_id}: {os.getpid()}")
                        self.publish_frames(frame, image_byte, request_id, watch_id, ack_id, camera_id)
                    except Exception as e:
                        self.logger.error(f"Error publishing live raw: {str(e)}")
                    
                    
                    if stream == 'continuous':
                        self._handle_continous_stream(executor, fr_id, frame, image_byte, request_id, watch_id, ack_id, camera_id,thread_id, processing_futures)
                    elif stream == 'capture':
                        self._handle_capture_stream(executor, fr_id, frame, image_byte, request_id, watch_id, ack_id, camera_id, slice_name, processing_futures)
                    fr_id += 1
            except Exception as e:
                self.logger.error(f"Exception in processing frames: {str(e)}")
            self._wait_for_futures(processing_futures)



    # Retrieves a frame from the queue, with error handling for consecutive missing frames.
    def _get_frame_from_queue(self, frame_queue: Queue):
        try:
            frame = frame_queue.get(timeout=1)  # Try to get a frame
            self.missing_frame_count = 0       # Reset counter on successful retrieval
            return frame
        except Exception as e:
            self.missing_frame_count += 1      # Increment counter on failure
            if self.missing_frame_count >= 20: # Log error only if 20 frames are missed consecutively
                self.logger.error(f"Error: 20 consecutive frames missing from queue. Last error: {str(e)}")
                self.missing_frame_count = 0     # Reset counter after logging the error
            return None
        
    # Converts the frame to bytes, with error handling.
    def _convert_frame_to_bytes(self, frame):
        try:
            return self.image_to_bytes(frame)
        except Exception as e:
            self.logger.error(f"Error converting frame to bytes: {str(e)}")
            return None

    # Handles live stream publishing.
    def _handle_continous_stream(self, executor, fr_id, frame, image_byte, request_id, watch_id, ack_id, camera_id,thread_id, processing_futures):
        try:                                   
            self.publisher.publish_live_stream(fr_id, frame, image_byte, request_id, watch_id, ack_id, camera_id,thread_id)
        except Exception as e:
            self.logger.error(f"Error publishing live stream: {str(e)}")
        if self.live_snap.is_set():
            self._submit_capture_result(executor, fr_id, frame, image_byte, request_id, watch_id, ack_id, processing_futures)
            self.mqtt.publish_message(STATUS_TOPIC, self.build_status(device_id=DEVICE_ID, watch_id=watch_id, request_id=request_id, ack_id=ack_id, status="CAPTURED", message=""))



    # Handles raw frame publishing. 
    def _handle_capture_stream(self, executor:ThreadPoolExecutor, fr_id, frame:np.ndarray, image_byte, request_id:str, 
                               watch_id:str, ack_id:str, camera_id:str, slice_name:str, processing_futures:list):
        if self.capture.is_set():
            self.logger.info(f"Size of the frame {frame.shape}")
            self._submit_capture_result(executor, fr_id, frame, image_byte, request_id, watch_id, camera_id, ack_id, slice_name, processing_futures)
            self.mqtt.publish_message(STATUS_TOPIC, self.build_status(device_id=DEVICE_ID, watch_id=watch_id, request_id=request_id, ack_id=ack_id, status="CAPTURED", message=""))
            self.logger.info(f"Capture result published for {camera_id} at frame with watch_id {watch_id}")
    
    
    
    # Submits the capture result to be processed asynchronously.
    def _submit_capture_result(self, executor:ThreadPoolExecutor, fr_id:int, frame:np.ndarray, image_byte, request_id:str, watch_id:str, src_id:str, ack_id:str, slice_name:str, processing_futures:list):
        try:
            future = executor.submit(self.publisher.publish_capture_result, fr_id, frame.copy(), slice_name,  image_byte, request_id, watch_id, src_id,  ack_id, self.barrier)
            processing_futures.append(future)
            if self.barrier.wait() == 0:
                self.capture.clear()
                self.logger.info(f"Capture flag is set by {os.getpid()}")
                self.barrier.reset() 
        except Exception as e:
            self.logger.error(f"Error publishing capture result: {str(e)}")
    
    # Function to wait for futures:
    def _wait_for_futures(self, processing_futures:list[ThreadPoolExecutor]):
        try:
            for future in processing_futures:
                future.result()  # Block until each future completes
        except Exception as e:
            self.logger.error(f"Error waiting for processing futures: {str(e)}")
            
    # Function to do the Failure Report:
    def _report_failure(self, device_id, watch_id, request_id, reason):
        self.logger.error(reason)
        return self.build_status(device_id=device_id, 
                                 watch_id=watch_id, 
                                 request_id=request_id, 
                                 status="FAILED", 
                                 message=reason)
    
    # Function to Convert:
    def image_to_bytes(self, image: np.ndarray, quality=30):
        if not isinstance(image, np.ndarray):
            raise ValueError("Input must be a numpy array")
        try:
            _, encoded_image = cv2.imencode('.jpg', image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            img_byte = encoded_image.tobytes()
            return base64.b64encode(img_byte).decode('utf-8')
        except cv2.error as e:
            raise RuntimeError(f"Error encoding image: {str(e)}")
        
    # Function the to publish the raw stream:
    def publish_frames(self, frame:np.ndarray, img_byte, request_id:str, watch_id:str, ack_id:str, camera_id:str):
        try:
            shape = frame.shape[:2]
            shape = {'width': shape[1], 'height': shape[0]}
            stream_result = {
                "result_type": "Predefined types",
                "request_id": request_id,
                "watch_id": watch_id,
                "image": img_byte,
                "result": [
                    {
                        "shape": shape,
                        "ack_id": ack_id,
                        "payload": ''
                    }
                ]
            }
            self.mqtt.publish_message(STREAM_TOPIC + "/" + watch_id +"/"+ camera_id, stream_result)
        except Exception as e:
            self.logger.error(f"Error publishing live raw images: {e}")



