# Importing the Modules:
from engine.logger import WatchLogger
from optical_reader.character_reader_v2 import CharacterReader_v2
# Importing the Packages:
import re
import cv2 as cv
import numpy as np
import Levenshtein
import matplotlib.pyplot as plt
from difflib import SequenceMatcher




class TextSimilarityChecker:
    
    def __init__(self, reader):
        self.reader = reader
        self.logger = WatchLogger.get_logger()
        self.reader_v1 = CharacterReader_v2()

    # Function to do Text Check:
    def text_check(self, source_image: np.ndarray, input_image: np.ndarray):
        try:
            # Validate that source_image and input_image are not empty
            if source_image is None or source_image.size == 0:
                self.logger.error("Source image is empty or invalid.")
                return 2.0
            if input_image is None or input_image.size == 0:
                self.logger.error("Input image is empty or invalid.")
                return 2.0
            # Additional check to ensure images are valid for OpenCV processing
            if len(source_image.shape) < 2 or len(input_image.shape) < 2:
                self.logger.error("Invalid image dimensions.")
                return 2.0
            source_text, source_success = self._safe_read_text(source_image)
            target_text, target_success = self._safe_read_text(input_image)

            # self.logger.info(f"Source Text: {source_text}, Target Text: {target_text}")
            # Handle cases where text reading failed
            if not source_success or not target_success:
                return 3.0
            # Handle cases where text is missing in either image
            if source_text and not target_text:
                return 4.0
            if not source_text or not target_text:
                return 1.0
            # Calculate text similarity if both texts are valid
            text_similarity = self.calculate_text_similarity(source_text, target_text)
            self.logger.info(f"Text Similarity {round(text_similarity, 2)}")
            return round(text_similarity, 2)
        except Exception as e:
            # Log the exception with details
            self.logger.error(f"Error in text_check: {e}")
            return -1.0  # Return -1.0 similarity in case of any error
    
    # Function to read text :
    def _safe_read_text(self, image:np.ndarray):
        try:
            if image is None or image.size == 0:
                self.logger.error("Image is empty or None")
                return None, False
            if len(image.shape) != 3:
                self.logger.error(f"Unexpected image shape: {image.shape}")
                return None, False
            if image.shape[2] == 1:
                image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
            text = self.reader_v.extract_text(image)
            return text, True
        except Exception as e:
            self.logger.error(f"Error reading text from image: {e}")
            return None, False

    
    # Function to check the Text Similarity:
    @staticmethod
    def calculate_text_similarity(list1, list2):
        if not list1 or not list2:
            return 0.0
        min_len = min(len(list1), len(list2))
        total_similarity = sum(
            1 - (Levenshtein.distance(list1[i], list2[i]) / max(len(list1[i]), len(list2[i])))
            for i in range(min_len)
            if list1[i] and list2[i]
        )
        return total_similarity / min_len
    

    
    # Compare Text 
    def correct_ocr_prediction(self, text:str):
        self.logger.info(f"Text Read = {text}")