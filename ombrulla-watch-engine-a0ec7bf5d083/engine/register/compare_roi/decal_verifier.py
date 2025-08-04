
from .alignment import ImageAligner
from engine.logger import WatchLogger
from .structural_diff.resnet import ResnetDiff
from .text_similarity import TextSimilarityChecker
from .structural_diff.structural_similarity import  StructuralDifference
from .loadmax_classifier import DecalClassifier
from .yolo_detector import YoloDecalClassifier

import concurrent.futures  # For parallel processing
import numpy as np
import time
import os
import cv2 as cv

class DecalVerifier:
    
    def __init__(self, reader, structural_thresh = 0.70, text_thresh = 0.70, vector_thresh = 0.70, wheel_load_thresh = 0.85, rotation_threshold = 7, min_keys = 24):
        self.logger = WatchLogger.get_logger()  
        self.text_thresh = text_thresh
        self.vector_thresh = vector_thresh
        self.structural_thresh = structural_thresh
        self.rotation_threshold = rotation_threshold
        self.wheel_load_thresh = wheel_load_thresh
        self.min_keys = min_keys

        # Initialize reusable objects
        self.vector = ResnetDiff()
        self.yolo = YoloDecalClassifier()
        self.classifier = DecalClassifier()

        self.structural_diff_checker = StructuralDifference()
        self.text_similarity_checker = TextSimilarityChecker(reader=reader)

    
    # Main function to check the decals:
    def check_decals(self, source_image, other_sources:list[np.ndarray], target_image, input_image, label_meta, label_name:str, filters=None):
        """
        Optimized decal similarity checker.
        Args:
            source_image (np.ndarray): Source image decal.
            target_image (np.ndarray): Input image decal.
            input_image (np.ndarray): Full input image.
            label_meta (dict): Metadata (e.g., is_text).
            filters (list, optional): List of filters to apply. Defaults to None.
        Returns:
            tuple: Cumulative score, log messages, and result dictionary.
        """
        try:
            start_time = time.time()
            src_list = other_sources + [source_image]
            # Align target image
            target_image_aligned, best_ref ,angle, good_matches = self._align_image(src_list, target_image)
            log_messages = []
            if good_matches == 0:
                if self.plain_image_checker(target_image_aligned):
                    self.logger.info(f"Decal {label_name} missing becasue of less no of key points {good_matches} minimum needed is {self.min_keys}")
                    log_messages.append("DECAL MISS")
                    return 0, log_messages, {"detection_result": False}
                else:
                    log_messages.append("WRONG DECAL")
                    return 0, log_messages, {"detection_result": False}
            if good_matches < self.min_keys:
                log_messages.append("WRONG DECAL")
                self.logger.info(f"Decal {label_name} miss match becasue of less no of key points {good_matches} minimum needed is {self.min_keys}")
                return 0, log_messages, {"detection_result": False}
            
       
            
            # Detect the Wheel Load Max:
            if "DECAL-WheelLoad" in label_name:
                orginal_text =  label_meta['text']
                # decal_varients  = 
                yolo_result = self.yolo.predict_decal(target_image_aligned)
                score, _ = self.structural_diff_checker.get_difference(best_ref, target_image_aligned)
                self.logger.info(f"PREDICTED:{yolo_result}, ACTUAL :{orginal_text}")
                if yolo_result != orginal_text:
                    if score <= self.wheel_load_thresh:
                        self.logger.info(f"Decal {label_name} is wrong because Yolo Prediction is {yolo_result} and it should be {orginal_text} but got a score of {score:.2f}")
                        log_messages.append("WRONG DECAL")
                        return 0, log_messages, {"detection_result": False}
                else:
                    log_messages.append("NO DEFECT")
                    self.logger.info("Weight Decal iS OK.")
                    return 1.0, log_messages, {"detection_result": True}
                
            # Determine applicable filters
            filters = filters or self._determine_filters(label_meta)
            filter_map = self._get_filter_map()
            # Execute filters in parallel
            module_results = {"Rotation": {"Result": round(angle, 2) if angle is not None else None}}
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future_results = {
                    executor.submit(filter_map[filter_name], best_ref, target_image_aligned, input_image): filter_name
                    for filter_name in filters if filter_name in filter_map
                }
                for future in concurrent.futures.as_completed(future_results):
                    filter_name = future_results[future]
                    try:
                        result = future.result()
                        module_results[filter_name] = {"Result": result}
                    except Exception as e:
                        self.logger.error(f"Error in {filter_name} filter: {e}")
                        module_results[filter_name] = {"Result": None}
            # Calculate total score
            total_score, messages, final_result = self.__calculate_total_score(module_results)
            elapsed_time = time.time() - start_time
            self.logger.info(f"Decal {label_name} check completed in {elapsed_time:.2f} seconds"f" Log Message:- {messages}")
            return total_score, messages, final_result
        except Exception as e:
            self.logger.error(f"Error in check_decals: {e}", exc_info=True)
            return None, ["Error"], False

    # Align the target image to the source image and compute rotation angle.
    def _align_image(self, source_image, target_image):
        try:
            aligned, best_ref, angle, good_matches = ImageAligner.align_and_get_angle(target_image, source_image, logger=self.logger)
            return aligned, best_ref, angle, good_matches
        except Exception as e:
            self.logger.error(f"Alignment error: {e}")
            return target_image, None, None, None 
    
    # Determine the applicable filters based on label metadata.
    def _determine_filters(self, label_meta):
        filters = ["Structural_similarity", "Vector"]
        if label_meta.get("is_text", False):
            filters.append("Text")
        return filters


    # Return the mapping of filter names to methods.
    def _get_filter_map(self):
        return {
            "Text": self._text_check,
            "Structural_similarity": self._structural_difference,
            "Vector": self._vector_check,
        }
        
    #  Compute structural difference.
    def _structural_difference(self, reference_image, input_image, source_image):
        return self.structural_diff_checker.get_difference(reference_image, input_image, source_image)

    # Perform text similarity check.
    def _text_check(self, reference_image, input_image, source_image):
        return self.text_similarity_checker.text_check(reference_image, input_image)


    # Compare image vectors.
    def _vector_check(self, reference_image, input_image, source_image):
        return self.vector.vector_comparison(reference_image, input_image)
    
    # Function to check if the decals are present or Not:
    def plain_image_checker(self, image:np.ndarray, thresh = 50):
        try:
            if len(image.shape) == 3:
                image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            std_dev = np.std(image)
            return std_dev < thresh
        except Exception as e:
            self.logger.info(f"Error Checking Image is plain {str(e)}")
            return False


    # Calculate the total score using thresholds.
    def __calculate_total_score(self, module_results, structural_thresh=None, text_threshold=None, rotation_threshold=None, vector_thresh=None):
        structural_thresh = structural_thresh or self.structural_thresh
        text_threshold = text_threshold or self.text_thresh
        vector_thresh = vector_thresh or self.vector_thresh
        rotation_threshold = rotation_threshold or self.rotation_threshold
        log_messages = []
        
        # Process vector similarity
        if "Vector" in module_results:
            vector_result = module_results["Vector"].get("Result", 0)
            if vector_result is not None:
                if vector_result <= vector_thresh:
                    self.logger.info(f"Vector similarity is {vector_result:.2f} and minimum is {vector_thresh}")
                    log_messages.append(f"WRONG DECAL")
                    return 0.0, log_messages, {"detection_result": False}
                    
            
        # Process structural similarity
        if "Structural_similarity" in module_results:
            structural_result, boxses = module_results["Structural_similarity"].get("Result", 0)
            if structural_result <= structural_thresh:
                self.logger.info(f"Structural_similarity is {structural_result:.2f} and minimum is {structural_thresh}")
                log_messages.append(f"WRONG DECAL")
                return 0.0, log_messages, {"detection_result": False}
            
        # # Process text similarity
        # if "Text" in module_results:
        #     text_result = module_results["Text"].get("Result", 0)
        #     if text_result <= text_threshold:
        #         log_messages.append("Text Mismatch")
        #         return 0.0, log_messages, {"detection_result": False}
        
        # Check rotation
        if "Rotation" in module_results:
            angle = module_results["Rotation"].get("Result")
            if angle is not None:
                if abs(angle) >= rotation_threshold:
                    # log_messages.append("Decal Rotation")
                    log_messages.append(f"Decal Rotation {angle} Degree")
                    return 0.0, log_messages, {"detection_result": False}
                
        # All checks passed
        log_messages.append("NO DEFECT")
        return 1.0, log_messages, {"detection_result": True}
