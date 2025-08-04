
# Impprtimg the modules: 
from engine.logger import WatchLogger
from .craft.text_detector import TextDetector

# Importing the Paddle OCR MODEL:
from engine.config import PADDLE_REC, PADDLE_CLS, PADDLE_DET

# Importing Required Modules
import re
import math
import cv2 as cv
import numpy as np
from paddleocr import PaddleOCR
from typing import List, Tuple, Union


class CharacterReader_v2:
    
    def __init__(self):
        
        self.logger = WatchLogger.get_logger()
        try:
            self.merger = MergeTextBox()
            self.converter = NumericalConverter()
            self.paddle_ocr = PaddleOCR(use_angle_cls=True,
                                det_model_dir = PADDLE_DET,
                                rec_model_dir = PADDLE_REC,
                                cls_model_dir = PADDLE_CLS,
                                download_models = False,
                                lang='en', 
                                show_log=False, 
                                use_gpu=True)
           
        except Exception as e:
            self.logger.error(f"Error Initialising Paddle OCR Model: {str(e)}")
            
            
    # Read Text:
    def read_text(self, image: np.ndarray) -> str:
        try:
            extracted_data = self.extract_text(image)    
            formatted_text = self.format_detections(extracted_data)
            merged_data = self.merger.merge_close_boxes(formatted_text, image.shape)
            converted = self.converter.preprocess_text(merged_data)
            image_out = self.draw_boxes(image, merged_data)
            # if merged_data is None or image_out is None:
            #     self.logger.error("No Text Detected")
            #     return None, None
            return merged_data, image_out
        except Exception as e:
            self.logger.error(f"Error Reading Text with Paddle OCR: {str(e)}")
            return None, None
    
    # Function to Extract the Text-Data:
    def extract_text(self, image: np.ndarray, conf_thresh:float = 0.7)-> list[dict]:
        result = self.paddle_ocr.ocr(image, cls=True)
        extracted_data = []
        for line in result[0]:  # PaddleOCR returns a nested list
            bbox, (text, confidence) = line
            if confidence < conf_thresh:
                continue
            extracted_data.append({"text": text, "bbox": bbox})
        return extracted_data

    # Function to Draw the Boxes:
    def draw_boxes(self, image: np.ndarray, detections: dict):
        try:
            for idx, item in detections.items():
                bbox = np.array(item["bbox"], dtype=np.int32)
                text = f"{idx}"
                cv.polylines(image, [bbox], isClosed=True, color=(0, 255, 0), thickness=1)
                x, y = bbox[0]
                cv.putText(image, text, (x, y - 10), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv.LINE_AA)
            return image
        except Exception as e:
            self.logger.error(f"Error Drawing Boxes: {str(e)}")
            return None

    
    # Formats detections by sorting and numbering them in reading order
    def format_detections(self, detections: list) -> tuple:
        detections.sort(key=lambda x: (x["bbox"][0][0], x["bbox"][0][1]))  # Sort by y, then x
        formatted_text = {}
        for idx, item in enumerate(detections):
            formatted_text[f"{idx+1}"] = {"text":self.clean_text(item['text']), "bbox":item['bbox']}
        return formatted_text
    
 
    # Function to clean Text:
    def clean_text(self, text: str) -> str:
        # Remove parentheses and surrounding whitespace
        text = text.replace("(", "").replace(")", "").strip()
        # Remove specific unwanted characters
        text = text.replace("#", "")
        # Handle common OCR mistakes
        text = text.replace("O", "0")  # Replace letter O with number 0
        # Standardize units
        text = text.replace("mph", "m/h")
        # Handle special concatenated texts
        if "lb" in text:
            # Ensure space before lb
            text = text.replace("lb", " lb").strip()
        if "kg" in text:
            # Ensure space before kg
            text = text.replace("kg", " kg").strip()
        if "m/s" in text:
            # Ensure space before m/s
            text = text.replace("m/s", " m/s").strip()
        if "m/h" in text:
            # Ensure space before m/h
            text = text.replace("m/h", " m/h").strip()
        # Remove any double spaces that might have been created
        text = " ".join(text.split())
        return text
    
    
    
class MergeTextBox:
    
    def __init__(self):
        self.logger = WatchLogger.get_logger()  
    
    # Function to get the center of the Box:
    def get_box_center(self, bbox):
        x_coords, y_coords = zip(*bbox)
        center_x = sum(x_coords) / 4
        center_y = sum(y_coords) / 4
        return center_x, center_y

    # Function to check the center of the box:
    def box_distance(self, box1, box2):
        center1 = self.get_box_center(box1)
        center2 = self.get_box_center(box2)
        return math.sqrt((center1[0] - center2[0]) ** 2 + (center1[1] - center2[1]) ** 2)

    # Function to Merge:
    def merge_boxes(self, box1, box2):
        points = box1 + box2
        min_x = min(p[0] for p in points)
        max_x = max(p[0] for p in points)
        min_y = min(p[1] for p in points)
        max_y = max(p[1] for p in points)
        return [[min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y]]
    
    # Check if the Boxes are touching togather:
    def are_boxes_touching(self, box1, box2, padding=5):
        try:
            if not box1 or not box2:  # Ensure boxes are not empty
                self.logger.error(f"Box not available")
                return False
            
            box1 = np.array(box1, dtype=np.int32).reshape(-1, 2)  # Ensure correct shape
            box2 = np.array(box2, dtype=np.int32).reshape(-1, 2)
            if box1.shape[0] < 4 or box2.shape[0] < 4:  # Ensure valid box format
                self.logger.error(f"Invalid Box Format")
                return False
            x1, y1, w1, h1 = cv.boundingRect(box1)
            x2, y2, w2, h2 = cv.boundingRect(box2)
            return not (x1 > x2 + w2 + padding or  # box1 is too far right
                        x2 > x1 + w1 + padding or  # box2 is too far right
                        y1 > y2 + h2 + padding or  # box1 is too far below
                        y2 > y1 + h1 + padding)    # box2 is too far below
        except Exception as e:
            self.logger.error(f"Error Checking if Boxes are Touching: {str(e)}")
            return False
    
    # Function to merge:
    def merge_close_boxes(self, data, image_size, scale_factor=0.05, min_thresh=20, max_thresh=100, padding=5):
        try:
            width, height, _ = image_size
            threshold = max(min_thresh, min(((width * scale_factor + height * scale_factor) / 2), max_thresh))
            merged = {}
            used_indices = set()
            new_index = 1  # Start sequential numbering from 1
            keys = sorted(data.keys(), key=int)
            for i, key1 in enumerate(keys):
                if key1 in used_indices:
                    continue
                individual_texts = [data[key1]['text']]  # List of texts from merged boxes
                current_text = data[key1]['text']
                current_bbox = data[key1]['bbox']
                for j, key2 in enumerate(keys[i + 1:]):
                    if key2 in used_indices:
                        continue
                    # Conditions:
                    distance = self.box_distance(current_bbox, data[key2]['bbox'])
                    touching = self.are_boxes_touching(current_bbox, data[key2]['bbox'], padding)
                    if distance < threshold or touching:
                        individual_texts.append(data[key2]['text'])
                        current_bbox = self.merge_boxes(current_bbox, data[key2]['bbox'])
                        used_indices.add(key2)
                merged[new_index] = {'text': individual_texts, 'bbox': current_bbox}
                used_indices.add(key1)
                new_index += 1  
            return merged
        except Exception as e:
            self.logger.error(f"Error Merging Text Boxes: {str(e)}")
            return None
        


class NumericalConverter:
    
    def __init__(self):
        # Conversion factors
        self.logger = WatchLogger.get_logger()
        
        # Dynamic conversion factors
        self.conversions = {
            "m": {"ft": 3.28084},      # meters to feet
            "ft": {"m": 0.3048},       # feet to meters
            "kg": {"lb": 2.20462},     # kg to pounds
            "lb": {"kg": 0.453592},    # pounds to kg
            "N": {"lb": 0.224809},     # Newtons to pounds
            "lb": {"N": 4.44822},      # pounds to Newtons
            "m/s": {"mph": 2.23694},   # meters per second to miles per hour
            "m/h": {"mps": 0.277778}   # meters per hour to meters per second
        }

    # Correct OCR misinterpretations in weight units.
    def fix_ocr_errors(self, value:str, unit:str):
        try:
            value = re.sub(r'(\d+)1\s*b', r'\1lb', value)  
            value = re.sub(r'(\d+) b', r'\1lb', value)  
            return value.strip(), unit
        except Exception as e:
            self.logger.error(f"Error Fixing OCR Errors: {str(e)}")
            return value, unit

    # Extract numerical values and their corresponding units from text.
    def extract_number_unit(self, text):
        try:
            return re.findall(r"(\d+\.?\d*)\s*([a-zA-Z/%]+)", text) or []
        except Exception as e:
            self.logger.error(f"Error extracting numbers: {str(e)}")
            return []

    # Process and normalize text data.
    def preprocess_text(self, data: dict) -> dict:
        try:
            processed_data = {}
            for key, item in data.items():
                text_list = item["text"]
                bbox = item["bbox"]
                normalized_text = []
                if len(text_list) == 1:
                    normalized_text.append(text_list[0])
                else:
                    # Process each pair of values in the text list
                    for i in range(0, len(text_list), 2):
                        if i+1 < len(text_list):
                            extracted1 = self.extract_number_unit(text_list[i])
                            extracted2 = self.extract_number_unit(text_list[i+1])
                            if len(extracted1) == 1 and len(extracted2) == 1:
                                value1 = self.fix_ocr_errors(extracted1[0][0], extracted1[0][1])
                                value2 = self.fix_ocr_errors(extracted2[0][0], extracted1[0][1])
                                print(value1,"======",value2)
                                try:
                                    pass
                                    # value1 = float(value1)
                                    # value2 = float(value2)
                                    # print(value1, unit1, "======", value2, unit2)
                                    # converted_value1, converted_unit1 = self.convert_units(value1, unit1)
                                    # converted_value2, converted_unit2 = self.convert_units(value2, unit2)
            #                             if converted_value1 == value2 and converted_unit1 == unit2:
            #                                 normalized_text.append(f"{value1} {unit1}")
            #                                 normalized_text.append(f"{value2} {unit2}")
            #                             elif converted_value2 == value1 and converted_unit2 == unit1:
            #                                 normalized_text.append(f"{value1} {unit1}")
            #                                 normalized_text.append(f"{value2} {unit2}")
            #                         else:
            #                             normalized_text.append(f"{value1} {unit1} | {value2} {unit2}")
                                except ValueError:
                                    continue  # Skip invalid conversions
            #     if normalized_text:
            #         processed_data[key] = {"text": normalized_text, "bbox": bbox}
            # return processed_data
        except Exception as e:
            self.logger.error(f"Error in text preprocessing: {e}")
            return None
