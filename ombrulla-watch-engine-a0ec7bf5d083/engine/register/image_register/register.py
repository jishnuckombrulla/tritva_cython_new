# Importing the Modules:
from .keyalligner import Align
from .detector  import ObjectDetector
from .orb_transformer import OrbAlliner
from .template_localiser import TemplateLocaliser
from engine.logger import WatchLogger


# Importing the Packages:
import os
import json
import base64
import time
import cv2 
import numpy as np
from pathlib import Path
from skimage.metrics import structural_similarity as ssim  # SSIM for image similarity



class ImageRegister:

    def __init__(self, aligner: Align, source: str) -> None:
        self.logger = WatchLogger.get_logger()
        self.detector = ObjectDetector()
        self.orb = OrbAlliner()
        self.template = TemplateLocaliser()
        self.aligner = aligner if aligner else Align()
        self.thresh_match = 550
        self.source_folder = source
        self.source_data = self._check_keys_presence(self._load_source_data())
        self.alignment_thresh = 0.5
        # self.aligner_v1 = ImageAlignerSuperGlue()
        if self.source_data:
            self.logger.info("Source data loaded.")

    # Property to get source folder path
    @property
    def source_path(self):
        return self.source_folder

    @staticmethod
    def decode_base64_to_array(data):
        """Convert base64-encoded data to a numpy array."""
        try:
            if isinstance(data, str):
                image_data = base64.b64decode(data)
            elif isinstance(data, bytes):
                image_data = data
            elif isinstance(data, np.ndarray):
                return data
            else:
                raise TypeError("Unsupported input type. Expected a base64 string, bytes, or a numpy array.")
            np_array = np.frombuffer(image_data, dtype=np.uint8)
            image = cv2.imdecode(np_array, cv2.IMREAD_COLOR)
            if image is None:
                WatchLogger.get_logger("image_register.log").error("Failed to decode base64 data to a valid image.")
            return image
        except Exception as e:
            WatchLogger.get_logger("image_register.log").error(f"Error decoding base64 data: {e}")
            return None

    @classmethod
    def from_json(cls, aligner: Align, json_path: str):
        """Class method to create an instance from a JSON file path."""
        if not os.path.exists(json_path):
            WatchLogger.get_logger("image_register.log").error(f"JSON file not found: {json_path}")
            return None
        with open(json_path, 'r') as file:
            data = json.load(file)
        return cls(aligner, data['source_folder'])  # Assuming the JSON contains 'source_folder' info.

    # Load the source data from the JSON file. 
    def _load_source_data(self):
        dataset_file = os.path.join(self.source_folder, "datasets", 'dataset.json')
        if not os.path.exists(dataset_file):
            self.logger.error(f"'{dataset_file}' not found")
            return []
        try:
            with open(dataset_file, 'r') as file:
                return json.load(file)
        except Exception as e:
            self.logger.error(f"Error loading source data: {e}")
            return []

    # Ensure required keys are present in the dataset. 
    def _check_keys_presence(self, data):
        required_keys = ['display_name', 'file_name', 'src_path', 'pickle_path', 'annotations', 'slice']
        for item in data:
            missing_keys = [key for key in required_keys if key not in item]
            if missing_keys:
                self.logger.error(f"Missing keys in the item: {missing_keys}")
        return data
    
    # Group source data by 'slice' field .
    def load_and_group_source_data(self):
        grouped_sources = {}
        for source in self.source_data:
            frame = source.get("slice")
            if frame:
                grouped_sources.setdefault(frame, []).append(source)
        return grouped_sources

    # Function to check if the image is plain or not:
    def _is_plain_image(self, image, threshold=10):
        try:
            gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            return np.std(gray_image) < threshold
        except Exception as e:
            self.logger.error(f"Error checking if image is plain: {e}")
            return False



    # Align the target image with the best match from the grouped sources .
    def align_and_find_best_match(self, input_image, grouped_sources, frame_name):
        try:
            max_key_points = 0
            best_cropped_img, best_source_img = None, None
            best_source_index = -1
            sources_for_frame = grouped_sources.get(frame_name, [])
            if not sources_for_frame:
                self.logger.error(f"No grouped sources found for frame: {frame_name}")
                return None, None, None, "No matched frame found."
            
            start_extract = time.time()
            input_kp, input_desc = self.aligner.extract_SIFT(input_image)
            if input_kp is None or input_desc is None:
                self.logger.error("Failed to Extract Keypoints.")
                return None, None, None, "Failed to Extract Keypoints."
            self.logger.info(f"Feature Extraction Time: {time.time()-start_extract:.2f} Seconds.")

            # Ittrating over multiple sources:
            for index, source in enumerate(sources_for_frame):
                try:
                    source_data = os.path.join(self.source_folder, "source")
                    source_img = cv2.imread(os.path.join(source_data, source["src_path"]))
                    source_pickel = os.path.join(source_data, source["pickle_path"])
                    if source_img is None or not os.path.exists(source_pickel):
                        self.logger.error(f"Error loading source image or pickel for: {source['src_path']}")
                        continue
                    aligned_img, key_points = self.aligner.align_image(source_img, input_image, source_pickel, input_keypoints=input_kp, input_descriptors=input_desc)
                    score, _ = ssim(cv2.cvtColor(source_img, cv2.COLOR_BGR2GRAY), cv2.cvtColor(aligned_img, cv2.COLOR_BGR2GRAY), full=True)
                    if score <= self.alignment_thresh:
                        self.logger.error(f"Image similarity is less score :{score:.2F} is less. Needed {self.alignment_thresh}")
                        return None, None, None, "Capture Image Properly."
                    if key_points > max_key_points:
                        max_key_points = key_points
                        best_cropped_img = aligned_img
                        best_source_img = source
                        best_source_index = index
                except Exception as e:
                    self.logger.error(f"Error processing source image: {e}")
                    continue
            # Condition 3: Check if the maximum key points are below the threshold
            if max_key_points  < self.thresh_match:
                self.logger.error(f"Image is not matched. Max key points: {max_key_points}. Minimum Required: {self.thresh_match}")
                return None, None, None, "Image not matched, lack of keypoints."
            # Condition 4: Check if the best-cropped image is too plain
            if self._is_plain_image(best_cropped_img):
                self.logger.error("Image is detected as plain based on the plainness threshold.")
                return None, None, None, "Image is not matched because of poor transformation."
            if len(sources_for_frame)==1:
                remaining_source = []
            else:
                remaining_source = [others for i, others in enumerate(sources_for_frame) if i != best_source_index]
            return best_cropped_img, best_source_img, remaining_source, None
        except Exception as e:
            return None, None, None, str(e)

    
    # Main function to allign 2 Images:
    def get_alligned(self, target_img, frame_name):
        try:
            # Decode target image
            target_image = self.decode_base64_to_array(target_img)
            if target_image is None:
                return None, None, None, "Invalid target image."
            # Load and group source data
            grouped_sources = self.load_and_group_source_data()
            best_cropped_img, best_source_img, other_sources, error_msg = self.align_and_find_best_match(target_image, grouped_sources, frame_name)
            if error_msg:
                return None, None, None, error_msg
            return best_cropped_img, best_source_img, other_sources, None
        except Exception as e:
            return None, None, None, str(e)
