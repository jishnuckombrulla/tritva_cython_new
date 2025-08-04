
# Importing the required libraries:
import os 
import cv2
import logging
import pandas as pd
from datetime import datetime
from contextlib import ExitStack
import threading
import time
from typing import Dict, List, Any
from datetime import datetime
import uuid
import random
from engine.logger import WatchLogger


# Importing the created modules
from config import *



# Logging:
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')



# Class to handle Result:
class ResultHandler:

    def __init__(self, output_path:str, watch_id:str):
        self.out_dir = output_path
        self.unique_ids_set = set()
        self.pixel_ratio = 0.01
        self.csv_file_full_path = self._initialize_csv_file(watch_id)
        self.max_track_id = self._get_max_track_id()
        self.max_counter_id = self._get_max_counter_id()
        self.start_time = time.time()
        self.cycle_length = 100
        

    # Function to Initilise the CSV:
    def _initialize_csv_file(self, watch_id):
        dataset_folder = os.path.join(self.out_dir, watch_id)
        os.makedirs(dataset_folder, exist_ok=True)
        return os.path.join(dataset_folder,'dataset.csv')
    

    # Get the Max_Track_id:
    def _get_max_track_id(self) -> int:
        try:
            if os.path.exists(self.csv_file_full_path):
                df = pd.read_csv(self.csv_file_full_path)
                max_track_id = df['track_sum'].max()
                return int(max_track_id) if not pd.isna(max_track_id) else 0
            else:
                return 0
        except Exception as e:
            logging.error(f"Error while getting max track_id: {e}")
            return 0
        
    # Get the Max_Track_id:
    def _get_max_counter_id(self) -> int:
        try:
            if os.path.exists(self.csv_file_full_path):
                df = pd.read_csv(self.csv_file_full_path)
                max_track_id = df['counter_id'].max()
                return int(max_track_id) if not pd.isna(max_track_id) else 0
            else:
                return 0
        except Exception as e:
            logging.error(f"Error while getting max track_id: {e}")
            return 0


    # Function to Write the CSV:
    def _write_to_csv(self, items):
        if not items:
            return
        file_exists = os.path.exists(self.csv_file_full_path)
        with ExitStack() as stack:
            file = stack.enter_context(open(self.csv_file_full_path, 'a', newline=''))
            pd.DataFrame(items).to_csv(file, index=False, header=not file_exists)

    
    # Function to get the unique Values:
    def _process_streaming(self, data, max_set_length=1000):
        try:
            # Construct a unique identifier using both track_sum and label
            track_sum = data.track_sum
            label = data.label
            if track_sum is not None and label is not None:
                unique_id = (track_sum, label)
                if unique_id not in self.unique_ids_set:
                    self.unique_ids_set.add(unique_id)
                    yield data
            # Clear the set if it exceeds the maximum length
            if len(self.unique_ids_set) >= max_set_length:
                self.unique_ids_set.clear()
        except Exception as e:
            # Handle exceptions, e.g., log the error
            print(f"Error while processing streaming data: {e}")
            # Optionally, you might want to continue or handle the error further


    # Function to get counter_id based on 5-second intervals
    def get_consistent_integer(self):
        elapsed_time = time.time() - self.start_time
        interval_index = int(elapsed_time // 5)
        id = (interval_index % self.cycle_length) + 1
        return self.max_counter_id+id

    

    # Function to do Data Cleaning:
    def _data_cleaning(self, data):
        cleaned_data = []
        for dat in data:
            try:
                if dat is None:
                    continue
                # Extracting and cleaning data
                frame_id = dat['frame_id']
                label = dat['class_list'][0] if dat.get('class_list') else None
                box_list = dat.get('box_list', {})
                if box_list and all(k in box_list for k in ('x', 'y', 'w', 'h')):
                    x, y, w, h = map(lambda val: round(val, 2), (box_list.get('x'), box_list.get('y'), box_list.get('w'), box_list.get('h')))
                else:
                    x = y = w = h = None
                score = dat['conf_list'][0] if dat.get('conf_list') else None
                track_id = dat['track_ids'][0] if dat.get('track_ids') else None
                new_track_id = self.max_track_id + track_id if track_id is not None else None
                counter_id = self.get_consistent_integer()
                area = round(w * h * self.pixel_ratio, 2) if w and h else None
                location = dat.get('location', None)
                # Date and time processing:
                current_datetime = datetime.now()
                date = current_datetime.strftime('%d/%m/%Y')
                time =  str(current_datetime.strftime('%H:%M:%S'))
                timestamp = int(current_datetime.timestamp())
                # Create prediction item:
                prediction_item = PREDICTION(
                    frame_id, label, x, y, w, h, score, track_id, new_track_id, counter_id, area, location, date, time, timestamp
                )
                cleaned_data.append(prediction_item)
            except Exception as e:
                # Handle the exception (e.g., log it or print an error message)
                print(f"Error processing data item: {e}")
                # Optionally, continue processing other items or break the loop if needed
                continue
        return cleaned_data
    


    # The main Function to do the predictions:
    def process_result(self, image, model_result, name, signal):
        try:
            cleaned = self._data_cleaning(model_result)
            unique_data = []
            for item in cleaned:
                for new_item in self._process_streaming(item):
                    unique_data.append(new_item)
            self._write_to_csv(unique_data)
            return unique_data
        except Exception as e:
            logging.error(f"Error during prediction: {e}")
            return []
        


    # Function to draw a bounding box:
    def draw_bounding_boxes(self, img, prediction_items, name, stop_signal:threading.Event):
        # Check if stop_signal is set
        if not stop_signal.is_set():
            for item in prediction_items:
                # Calculate bounding box coordinates
                x, y, w, h = int(item.x), int(item.y), int(item.w), int(item.h)
                x_tl = int(x - w / 2)
                y_tl = int(y - h / 2)
                x_br = int(x + w / 2)
                y_br = int(y + h / 2)
                # Draw the bounding box
                cv2.rectangle(img, (x_tl, y_tl), (x_br, y_br), (0, 255, 0), 2)  # Green bounding box
                # Prepare text for bounding box
                text = f"{item.label} ({item.track_sum})"
                text_x = x_tl
                text_y = y_tl - 10  # Adjust text position above the bounding box
                # Draw text above bounding box
                cv2.putText(img, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            # Display the image
            resized_img = cv2.resize(img, (640, 480))
            cv2.imshow(str(name), resized_img)
            cv2.waitKey(1)  # Wait for 1 ms to display the image




class DetectionConverter:
    
    
    
    def __init__(self):
        self.logger = WatchLogger.get_logger()
        self.defective = 0

    def _get_current_time_data(self) -> Dict[str, Any]:
        current_time = datetime.now()
        return {
            "date": current_time.strftime("%Y-%m-%d"),
            "time": current_time.strftime("%H:%M:%S"),
            "timestamp": int(current_time.timestamp())
        }

    def _calculate_bounding_box(self, points: List[Dict[str, int]]) -> Dict[str, int]:
        x = min(point["x"] for point in points)
        y = min(point["y"] for point in points)
        width = max(point["x"] for point in points) - x
        height = max(point["y"] for point in points) - y
        area = width * height
        return {"x": x, "y": y, "width": width, "height": height, "area": area}

    # Main function to convert data:
    def convert_data(self, input_data: Dict[str, Any], slice_name: str, watch_id: str, ack_id:str, source_id: str, frame_id: int, request_id: str) -> Dict[str, Any]:
        inspecting = len(input_data["result"])  # TODO need to check the logic is proper.
        defective = sum(1 for item in input_data["result"] if not item["status"])
        overall_score = (inspecting - defective) / inspecting if inspecting > 0 else 0.0
        status = overall_score >= 0.75
        # Generate the base output structure
        output = {
            "slice": slice_name,
            "watch_id": watch_id,
            "ack_id": ack_id,
            "source_id": source_id,
            "frame_id": frame_id,
            "request_id": request_id,
            "inspecting": inspecting,
            "defective": defective,
            "overall_score": overall_score,
            "status": status,
            "result": []
        }
        # Add time data
        time_data = self._get_current_time_data()
        # Process each detection item in input_data["result"]
        for idx, item in enumerate(input_data["result"], start=1):
            bbox = self._calculate_bounding_box(item["points"])
            result_item = {
                "detect_match_status": item["status"],
                "result_type": "Predefined types",
                "overall_score": overall_score,
                "label": item["label"],
                "label_id":item["label_id"],
                **bbox,
                "score": item["score"],
                "track_id": 0,           # Placeholder, to be replaced as needed
                "track_sum": 0,            # Placeholder, to be replaced as needed
                "counter_id": 0,           # Placeholder, to be replaced as needed
                "location": "Top",         # Default or can be calculated if needed
                **time_data,
                "status": str(item["status"]),
                "message": item["message"],
                "index": idx
            }
            output["result"].append(result_item)
        return output
    



    def convert_detection_data(self, input_data: Dict[str, Any],  watch_id: str, ack_id:str, source_id: str, frame_id: int, request_id: str) -> Dict[str, Any]:
        try:
            
            inspecting = input_data["track_id"]  # TODO need to check the logic is proper.
            if input_data["defective_status"] == 1:
                self.defective += 1

            overall_score = (inspecting - self.defective) / inspecting if inspecting > 0 else 0.0
            status = overall_score >= 0.75
            # inspecting = 5
            # defective = 2
            # overall_score = 0.75
            # status = True
            # Generate the base output structure
            time_data = self._get_current_time_data()
            output = {
                "slice": f"slice_{random.randint(0,500)}",
                "watch_id": watch_id,
                "ack_id": ack_id,
                "source_id": source_id,
                "frame_id": frame_id,
                "request_id": request_id,
                **time_data, 
                "track_id": input_data["track_id"], 
                "status": status,
                "result": input_data['defective_status']
            }

            backend_output =  {
                "slice": f"slice_{random.randint(0,500)}",
                "watch_id": watch_id,
                "ack_id": ack_id,
                "source_id": source_id,
                "frame_id": frame_id,
                "request_id": request_id,
                "inspecting": inspecting,
                "defective": self.defective,
                "overall_score": overall_score,
                "status": status,
                **time_data, 
                "result":[]
            
            }

            result_item = { "track_id": input_data["track_id"], 
                "status": status,
                "result": input_data['defective_status']}
            # Add time data
            
            backend_output['result']=[result_item]
            return output,backend_output

        except Exception as e:
            self.logger.error(f"Error converting detection data: {e}")

