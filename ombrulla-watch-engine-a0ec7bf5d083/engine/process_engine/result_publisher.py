


# Importing the modules:
from engine.config import *
from engine.mqtt import MqttConnection
from engine.logger import WatchLogger
from .result_handler import DetectionConverter
from detectors.image_detector import ImageDetector
from engine.process_engine.result_handler import ResultHandler
from engine.register.pixelaligner import ImageRegistorDetection



# Importing the Packages:
import re
import os
import sys
import cv2
import time 
import json
import base64
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Type, Optional
from multiprocessing.synchronize import Event, Barrier
from concurrent.futures import ThreadPoolExecutor
from threading import Thread

class ResultPublisher:

    _instances: Dict[str, 'ResultPublisher'] = {}  # Track instances by key (if multiple topics are needed)

    def __new__(cls: Type['ResultPublisher'], mqtt: 'MqttConnection', watch_id: str, item_name: str, *args, **kwargs) -> 'ResultPublisher':
        # Ensure only one instance per watch_id
        if watch_id not in cls._instances:
            instance = super().__new__(cls)
            cls._instances[watch_id] = instance
        return cls._instances[watch_id]
    

    def __init__(self, mqtt: 'MqttConnection', watch_id: str, item_name: str, stop_signal: Event, reader=None) -> None:
        """
        Initializes the ResultPublisher.
        Args:
            mqtt (MqttConnection): MQTT connection instance.
            watch_id (str): Watch ID for the publisher.
            item_name (str): Item name used for initialization.
            stop_signal (Event): Stop signal for stopping operations.
            reader (optional): Reader instance to be used as a plugin for ImageRegistorDetection.
        """
        if getattr(self, '_initialized', False):
            return  # Prevent reinitialization
        
        self.mqtt = mqtt
        self.watch_id = watch_id
        self.detector = None
        self.label_matching = None
        self.result_handler = None
        self.tracker = None
        self.logger = WatchLogger.get_logger()
        self.executor = ThreadPoolExecutor(max_workers=5)  # Adjust pool size as needed
        self.converter = DetectionConverter()
        self.register = None  # Initialize to None
        self._initialized = False  # Initialization flag
        self.stop_signal = stop_signal
        self.reader = reader  # Store the reader plugin
        self.item_name = item_name
        if item_name:
            self.initialize_register(item_name)



    # Function initilise image register:
    def initialize_register(self, item_name: str) -> None:
        if self._initialized:
            self.logger.warning("Register has already been initialized. Skipping.")
            return
        try:
            base_path = Path(__file__).resolve().parent
            watch_engine_path = base_path.parent.parent
            source_path = watch_engine_path / "storage" / self.normalize(item_name)
            self.register = ImageRegistorDetection(sources=str(source_path), threshold=None, reader=self.reader)
            self.logger.info(f"ImageRegistorDetection initialized with path {source_path} on process id {os.getpid()}")
            self._initialized = True
        except Exception as e:
            self.logger.error(f"Error initializing ImageRegistorDetection with path {source_path}: {e}")

            
    # Function to normalise the names:
    def normalize(self, name: str):
        pattern = re.compile('[\W_]+')
        return pattern.sub('_', name.strip()).lower().strip()
    
    
    # Function that is used to build the status:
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
    
##########################################################################################################################################################################################

    # Function to build the result:
    def build_result(self, request_id, watch_id, status, ack_id, payload):
        try:
            return {
                "result_type": status,
                "request_id": request_id,
                "watch_id": watch_id,
                "result": [
                    {
                        "ack_id": ack_id,
                        "payload": payload
                    }
                ]
            }
        # return result_dict
        except Exception as e:
            self.logger.error(f"Error building result: {e}")


# ##########################################################################################################################################################################################

    # Function to Decode Byte:
    def decode_image_from_bytes(self, img_bytes):
        try:
            # Convert the bytes back to a NumPy array
            np_array = np.frombuffer(img_bytes, dtype=np.uint8)
            # Decode the NumPy array into an image
            img = cv2.imdecode(np_array, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("The byte data could not be decoded into a valid image.")
            return img
        except Exception as e:
            self.logger.error(f"Error decoding image from bytes: {e}")

##########################################################################################################################################################################################
    
    # Function to convert the Register data to Uniform datastructure:
    def convert_to_item_dict(self, input_data):
        try:
            result = []
            # Assume frame_id, track_id, track_sum, counter_id, and other values are pre-defined or dynamically generated.
            frame_id = 1  # Example value, modify as needed
            track_id = 100  # Example value, modify as needed
            track_sum = 0  # Example value, modify as needed
            counter_id = 0  # Example counter_id, modify as needed
            for item in input_data:
                points = item.get('points', [{'x': 0, 'y': 0}])  # Default to [(0, 0)] if points are missing
                x_min = min([p.get('x', 0) for p in points])
                y_min = min([p.get('y', 0) for p in points])
                x_max = max([p.get('x', 0) for p in points])
                y_max = max([p.get('y', 0) for p in points])
                # Calculate width and height
                w = x_max - x_min
                h = y_max - y_min
                # Generate a current timestamp, date, and time
                timestamp = datetime.now().timestamp()
                date = datetime.now().strftime('%Y-%m-%d')
                time = datetime.now().strftime('%H:%M:%S')
                # Handle optional keys, providing defaults if missing
                label = item.get('label', 'unknown')  # Default to 'unknown' if label is missing
                score = item.get('score', 0.0)        # Default to 0.0 if score is missing
                status = item.get('status', False)    # Default to False if status is missing
                message = item.get('message', '')     # Default to empty string if message is missing
                # Convert the item to the desired dict structure
                item_dict = {
                    'frame_id': frame_id,
                    'label': label,
                    'x': x_min,
                    'y': y_min,
                    'w': w,
                    'h': h,
                    'score': score,
                    'track_id': track_id,
                    'track_sum': track_sum,
                    'counter_id': counter_id,
                    'counter_dummy': counter_id + 1000,
                    'area': w * h,
                    'location': 'Top',  # Default value, modify logic if needed
                    'date': date,
                    'time': time,
                    'timestamp': timestamp,
                    'status': status,    # Added status field
                    'message': message   # Added message field
                }
                result.append(item_dict)
                counter_id += 1
            return result
        except Exception as e:
            self.logger.error(f"Error converting to item dictionary: {e}")
    

##########################################################################################################################################################################################
    
    def save_result(self, json_result: dict, image: np.ndarray, watch_id: str, filename: str, quality=30):
        try:
            # Create directories based on the current date and watch_id
            current_date = datetime.now().strftime('%Y-%m-%d')
            base_dir = os.path.join(RESULT_IMAGE, current_date)
            watch_dir = os.path.join(base_dir, f'watch_{watch_id}')
            os.makedirs(watch_dir, exist_ok=True)
            # Save JSON result to log file in the 'watch' folder
            log_file_path = os.path.join(watch_dir, "result_log.json")
            self._save_result_to_log(json_result, log_file_path)
            # Save the image asynchronously in the 'watch' folder
            self._save_image_async(image, watch_id, filename, watch_dir, quality)
        except Exception as e:
            self.logger.error(f"Error in save_result: {e}")
            
            

    # Check if the log file exists, if not, create an empty list to store the JSON results
    def _save_result_to_log(self, json_result: dict, log_file_path: str):
        if os.path.exists(log_file_path):
            with open(log_file_path, "r") as f:
                try:
                    log_data = json.load(f)
                    if not isinstance(log_data, list):
                        log_data = []
                except json.JSONDecodeError:
                    log_data = []
        else:
            log_data = []
        log_data.append(json_result)
        with open(log_file_path, "w") as f:
            json.dump(log_data, f, indent=4)

    # Function to save the image :
    def _save_image_async(self, image: np.ndarray, watch_id: str, filename: str, watch_dir: str, quality=30):
        try:
            resized_img = cv2.resize(image, (500, 500))
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]  # Lower quality for higher compression
            _, img_encoded = cv2.imencode('.jpg', resized_img, encode_param)
            filepath = os.path.join(watch_dir, f"out_{watch_id}_{filename}.jpg")
            self.executor.submit(self._write_image_to_file, img_encoded, filepath)
        except Exception as e:
            self.logger.error(f"Error saving image asynchronously: {e}")

    # Function to write the image:
    def _write_image_to_file(self, img_encoded: np.ndarray, filepath: str):
        try:
            with open(filepath, 'wb') as f:
                f.write(img_encoded.tobytes())  # Write directly to disk
        except Exception as e:
            self.logger.error(f"Error writing image to file: {e}")

 
    # Function to publish the capture result
    def publish_capture_result(self, frame_id: int, frame: np.ndarray, slice_name: str, img_byte, request_id: str, watch_id: str, source_id:str, ack_id: str, barrier:Barrier):
        try: 
            save_image_thread = Thread(target = self.save_input,
                                       args=(frame, slice_name, request_id)
            )
            save_image_thread.start()

            result, image_out = self.register.detect_register(frame, slice_name)
            if not result or isinstance(result, str) or image_out is None or (isinstance(image_out, np.ndarray) and not image_out.any()):
                error_msg = result if isinstance(result, str) else "No result returned from detect_register."
                self.mqtt.publish_message(f"{RESULT_TOPIC}/{watch_id}", {"status": False, "message":error_msg, "watch_id":watch_id,"slice":slice_name, "request_id":request_id,"ack_id":ack_id})
                self.mqtt.publish_message(RESULT_TOPIC, {"status": False, "message":error_msg, "watch_id":watch_id,"slice":slice_name, "request_id":request_id,"ack_id":ack_id})
                self.logger.info(f"Error in result detection: {error_msg} published from {os.getpid()}")
            else:
                image_code = result.get('image')
                encoded_image = base64.b64encode(image_code).decode('utf-8') if image_code else None
                json_result = self.converter.convert_data(result, slice_name, watch_id, ack_id, source_id, frame_id, request_id)
                json_result["image"]= encoded_image
                self.mqtt.publish_message(f"{RESULT_TOPIC}/{watch_id}", json_result)
                self.mqtt.publish_message(RESULT_TOPIC, json_result)
                self.logger.info(f"Result published from Ai-Engine from {os.getpid()} with Status of stop_signal {self.stop_signal.is_set()}")
                # Saving After Publishing:
                json_result = {k: v for k, v in result.items() if k != "image"}
                self.save_result(json_result, image_out, watch_id, slice_name)
            barrier.wait()
            if barrier.broken:
                self.logger.warning(f"Barrier broken in process {os.getpid()}")
            else:
                # This will only execute in the last process to reach the barrier
                if barrier.n_waiting == 0:  # This is the last process
                    self.stop_signal.set()
                    self.logger.info("All processes completed publishing. Stop signal set.")
            self.logger.info(f"Process {os.getpid()} completed and exiting")
            sys.exit(0)  # Clean exit
        except Exception as e:
            error_msg = "Failed to process image."
            self.mqtt.publish_message(f"{RESULT_TOPIC}/{watch_id}", {"status": False, "message":error_msg, "watch_id":watch_id,"slice":slice_name, "request_id":request_id,"ack_id":ack_id})
            self.mqtt.publish_message(RESULT_TOPIC, {"status": False, "message":error_msg, "watch_id":watch_id,"slice":slice_name, "request_id":request_id,"ack_id":ack_id})
            self.logger.error(f"Published {error_msg} Error: {e} from {os.getpid()}", exc_info=True)
            barrier.wait()
            time.sleep(1)  # Wait for all processes to complete publishing
            sys.exit(1)


##########################################################################################################################################################################################


# Function to publish stream result:
    def publish_stream_datav2(self, frame, data, request_id, watch_id, ack_id, name):
        try:
            data = self.result_handler.process_result(frame, data, name, True)
            data = self.detection_v2(data)
            if data:
                # Prepare the result for publishing
                stream_result = {
                    "result_type": "Predefined types",
                    "request_id": request_id,
                    "watch_id": watch_id,
                    "result": [
                        {
                            "ack_id": ack_id,
                            "payload": data,
                        }
                    ]
                }
                self.mqtt.publish_message(RESULT_TOPIC, stream_result)
        except Exception as e:
            self.logger.error(f"Error publishing stream result: {e}")



##########################################################################################################################################################################################

    # Function the to publish the raw stream:
    def publish_live_raw(self, frame, img_byte, request_id, watch_id, ack_id, camera_id):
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

###########################################################################################################################################################################################



    # Function to publish the Live-Ressult:
    def publish_live_stream(self, fr_id, frame:np.ndarray, img_byte, request_id, watch_id, ack_id, camera_id, thread_id):
        pass
        # try:
        #     start_time = time.time()
        #     if self.label_matching is None or self.result_handler is None:
        #         # self.detector = ImageDetector(conf=0.5)
        #         self.temp = cv2.imread(r"D:\OMBRULLA\Object-Detection-IP\input\hikrobotics.png")
        #         self.label_matching = Label_Matching(self.temp)
        #         self.result_handler = ResultHandler(OUT_PATH, watch_id)
        #         # self.tracker = YOLO_Tracking(self.detector.model_names)
        #     box_frames, result  = self.process_stream(fr_id, frame)
        #     bounding_box_frames = self.image_to_bytes(box_frames)
        #     if result:
        #         self.publish_stream_data(frame, result, request_id, watch_id, ack_id,camera_id, thread_id,fr_id)
        #     shape = frame.shape[:2]
        #     shape = {'width': shape[1], 'height': shape[0]}
        #     stream_result = {
        #         "result_type": "Predefined types",
        #         "request_id": request_id,
        #         "watch_id": watch_id,
        #         "image": bounding_box_frames,
        #         "result": [
        #             {
        #                 "ack_id": ack_id,
        #                 "payload": {},
        #                 "shape": shape
        #             }
        #         ]
        #     }
        #     self.mqtt.publish_message(STREAM_TOPIC+"/"+watch_id+"/"+camera_id, stream_result)
        #     end_time = time.time()
        #     print(f"Time taken to publish live stream: {end_time - start_time}")
        # except Exception as e:
        #     self.logger.error(f"Error publishing live stream: {e}")

##########################################################################################################################################################################################

    
    # Function to publish stream result:
    def publish_stream_data(self, frame, data, request_id, watch_id, ack_id, source_id,name,frame_id):
        try:
            image_code = data.get('image')
            encoded_image = self.image_to_bytes(image_code)
            json_result = {k: v for k, v in data.items() if k != "image"}
            json_result,backend_json_result = self.converter.convert_detection_data(json_result, watch_id, ack_id, source_id, frame_id, request_id)
            json_result["image"]= encoded_image
            backend_json_result["image"]= encoded_image
            try:
                self.mqtt.publish_message(f"{RESULT_TOPIC}/{watch_id}", json_result)
                self.mqtt.publish_message(RESULT_TOPIC, backend_json_result)
            except Exception as e:
                self.logger.error(f"Error publishing  messge result: {e}")            
        except Exception as e:
            self.logger.error(f"Error publishing stream result: {e}")


##########################################################################################################################################################################################


    def image_to_bytes(self, image: np.ndarray, quality=30):
        if not isinstance(image, np.ndarray):
            raise ValueError("Input must be a numpy array")
        try:
            _, encoded_image = cv2.imencode('.jpg', image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            img_byte = encoded_image.tobytes()
            return base64.b64encode(img_byte).decode('utf-8')
        except cv2.error as e:
            self.logger.error(f"Error encoding image: {e}")
        

##########################################################################################################################################################################################

    # Function to do the capturing:
    def capture_frame(self, frame_id: int, frame: np.array, watch_id:str):
        try:
            if self.detector is None or self.result_handler is None or self.tracker is None:
                self.detector = ImageDetector(conf=0.5)
                self.result_handler = ResultHandler(OUT_PATH, watch_id)
                # self.tracker = YOLO_Tracking(self.detector.model_names)
            result = self.detector.detect(frame_id, frame)
            result_capture = self.detection_v1(result)
            result_capture = self.result_handler._data_cleaning(result_capture)
            result_capture = self.detection_v2(result_capture)
            return result_capture
        except Exception as e:
            self.logger.error(f"Error capturing frame: {e}")


##########################################################################################################################################################################################

    # Function to do detection:
    def detection_v1(self, detection_items):
        try:
            if not isinstance(detection_items, list):
                raise TypeError("Expected input to be a list of DetectionItem objects.")
            result = []
            # Ensure each item in the list is a DetectionItem instance
            for item in detection_items:
                try:
                    if not isinstance(item, DETECTION):
                        continue
                    # Append the dictionary to the result list
                    result.append(
                        {
                            "frame_id": item.frame_id,
                            "class_list": item.class_list,
                            "box_list": item.box_list,
                            "conf_list": item.conf_list,
                            "track_ids": item.track_ids,
                            "model_name": item.model_name, 
                        }
                    )
                except AttributeError as e:
                    self.logger.error(f"AttributeError: {e}")
                except Exception as e:
                    self.logger.error(f"Unexpected error: {e}")
            return result
        except TypeError as e:
            self.logger.error(f"TypeError: {e}")
            return []
        except Exception as e:
            self.logger.error(f"An unexpected error occurred: {e}")
            return []

##########################################################################################################################################################################################

    # Function to jsonify the result:
    def detection_v2(self, detection_items):
        try:
            if not isinstance(detection_items, list):
                raise TypeError("Expected input to be a list of DetectionItem objects.")
            result = []
            for item in detection_items:
                try:
                    if not isinstance(item, PREDICTION):
                        continue
                    item_dict = {
                        'frame_id': item.frame_id,
                        'label': item.label,
                        'x': item.x,
                        'y': item.y,
                        'w': item.w,
                        'h': item.h,
                        'score': item.score,
                        'track_id': item.track_id,
                        'track_sum': item.track_sum,
                        'counter_id': item.counter_id,
                        'counter_dummy': item.counter_id + 1000,  # Custom logic
                        'area': item.area,
                        'location': 'Top',  # Static value
                        'date': item.date,
                        'time': item.time,
                        'timestamp': item.timestamp
                    }
                    result.append(item_dict)
                except AttributeError as e:
                    self.logger.error(f"AttributeError: {e}")
                except Exception as e:
                    self.logger.error(f"Unexpected error: {e}")
            return result
        except TypeError as e:
            self.logger.error(f"TypeError: {e}")
            return []  # Return an empty list on type error
        except Exception as e:
            self.logger.error(f"An unexpected error occurred: {e}")
            return []

##########################################################################################################################################################################################

    # Function frames:
    def process_stream(self, frame_id: int, frame: np.ndarray):
        try:
            # Perform detection on the frame
            # result = self.detector.detect(frame_id, frame)
            start_time = time.time()
            frames,result = self.label_matching.main_function(frame_id,frame)
            end_time = time.time()
            print(f"Time taken for process_stream: {end_time - start_time} seconds")
            return frames,result
        except Exception as e:
            self.logger.error(f"An unexpected error occurred: {e}")
            return None  # Return None for any other exceptions

##########################################################################################################################################################################################


    def save_input(self, frame:np.ndarray, slice_name:str, request_id:str):
        try:
            directory = os.path.join("Captured", self.item_name)
            os.makedirs(directory, exist_ok=True)
            file_name = f"{slice_name}_{request_id}.jpg"
            file_path = os.path.join(directory, file_name)
            cv2.imwrite(file_path, frame)
        except Exception as e:
            self.logger.error("Failed")