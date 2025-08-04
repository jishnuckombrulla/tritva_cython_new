


import re
import cv2 as cv
import numpy as np
from typing import List, Tuple, Union
from difflib import get_close_matches
from engine.logger import WatchLogger
from paddleocr import PaddleOCR

# Importing the Paddle OCR MODEL:
from config import PADDLE_REC, PADDLE_CLS, PADDLE_DET

class CharacterReader_v1:

    def __init__(self):
        self.logger = WatchLogger.get_logger()
        try:
            self.paddle_ocr = PaddleOCR(use_angle_cls=True,
                                det_model_dir = PADDLE_DET,
                                rec_model_dir = PADDLE_REC,
                                cls_model_dir = PADDLE_CLS,
                                download_models = False,
                                lang='en', 
                                show_log=False, 
                                use_gpu=True)
        except Exception as e:
            self.logger.info(f"Error Initialising Paddle OCR Model: {str(e)}")
        
        # Define the valid models list
        self.valid_models = {
            "JCB S1932E ELECTRIC DRIVE", "JCB S2632E ELECTRIC DRIVE",
            "JCB S2646E ELECTRIC DRIVE", "JCB S3246E ELECTRIC DRIVE",
            "JCB S4046E ELECTRIC DRIVE", "JCB S4550E ELECTRIC DRIVE",
            "JCB S1530E", "JCB S1930E", "JCB S2032E",
            "JCB S2632E", "JCB S2646E", "JCB S3246E",
            "JCB S4046E", "JCB S4550E"
        }
    
    # Function to do the preprocessing:
    def preprocess_image(self, image: str | np.ndarray):
        try:
            if isinstance(image, str):
                image = cv.imread(image)
            return image
        except Exception as e:
            self.logger.error(f"Error preprocessing image: {str(e)}")
            return None

    # Function to Extract the Text:
    def extract_text(self, image: np.ndarray):
        try:
            image = self.preprocess_image(image)
            if image is None:
                raise ValueError("Invalid image input for text extraction.")
            paddleocr_result = self.paddle_ocr.ocr(image, cls=True)
            words = []
            for result in paddleocr_result:
                for line in result:
                    text = line[1][0]
                    words.append(text.upper())  # Convert to uppercase for consistency
            raw_text = " ".join(words)
            formatted_text = self.format_text(raw_text)
            return formatted_text
        except Exception as e:
            self.logger.error(f"Error extracting text: {str(e)}")
            return "UNKNOWN MODEL"
    
    # Function to format the text:
    def format_text(self, raw_text):
        try:
            if not raw_text.startswith("JCB"):
                raw_text = "JCB " + raw_text
            corrected_text = self.correct_ocr_errors(raw_text)
            closest_match = get_close_matches(corrected_text, self.valid_models, n=1, cutoff=0.5)
            result = closest_match[0] if closest_match else "UNKNOWN MODEL"
            return result
        except Exception as e:
            self.logger.error(f"Error formatting text: {str(e)}")
            return "UNKNOWN MODEL"
    
    # Function to do the correction.
    def correct_ocr_errors(self, text):
        try:
            replacements = {
                "5": "S", "8": "S", "0": "O", "O": "0",
                "3": "E", "E": "3", "B": "8", "G": "6",
                "DAIVE": "DRIVE", "ELETRIC": "ELECTRIC",
            }
            for wrong, correct in replacements.items():
                text = re.sub(rf'\b{wrong}\b', correct, text)
            text = re.sub(r'\bS{2,}', 'S', text)
            return text
        except Exception as e:
            self.logger.error(f"Error correcting OCR text: {str(e)}")
            return text
