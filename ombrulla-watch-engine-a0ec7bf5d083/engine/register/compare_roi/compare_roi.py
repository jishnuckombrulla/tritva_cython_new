# Importing the Modules:
from engine.config import CONFIG, RESULT_IMAGE
from engine.logger import WatchLogger
from .decal_verifier import DecalVerifier
from .search import FeatureBasedLocalizer
from engine.register.feed_back.accuracy_matrix import DecalInspectionMetrics


# Importing the Packages:
import os
import cv2
import json
import logging
import numpy as np
from typing import List, Dict, Any, Tuple, Union
from concurrent.futures import ThreadPoolExecutor




class CompareRegion:
    
    def __init__(self, source_path: str, threshold, reader):
        self.logger = WatchLogger.get_logger()
        self.source_path = source_path
        self.item_name = os.path.basename(os.path.normpath(self.source_path))
        self.threshold = 0.5 if threshold is None else threshold
        self.decal_verifier = DecalVerifier(reader=reader)
        self.matrix = DecalInspectionMetrics()
        self.decal_searcher = FeatureBasedLocalizer()
        self.executor = ThreadPoolExecutor(max_workers=2)  # Allow up to 2 concurrent file save tasks
        

    # Function to Log:
    @staticmethod
    def log_and_raise(logger: logging.Logger, message: str, exception: Exception = None) -> None:
        """Logs an error and raises it if provided."""
        if exception:
            logger.error(f"{message}: {str(exception)}", exc_info=True)
            raise exception
        else:
            logger.error(message)

    
    # Function to load the images:
    @staticmethod
    def load_image(image_path: str, logger: logging.Logger) -> np.ndarray:
        """Loads an image and handles any errors."""
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise FileNotFoundError(f"Image not found at {image_path}")
            return image
        except Exception as e:
            CompareRegion.log_and_raise(logger, "Error loading image", e)

    # Function to show:
    @staticmethod
    def show_image(image: np.ndarray, logger: logging.Logger) -> None:
        """Displays an image using OpenCV."""
        try:
            cv2.imshow('image', cv2.resize(image, (500, 500)))
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except Exception as e:
            CompareRegion.log_and_raise(logger, "Error showing image", e)
            
     # Function to get the Polygon Points:
    @staticmethod
    def get_polygon_points(polygon: List[Dict[str, int]], logger: logging.Logger) -> np.ndarray:
        """Converts a list of points into a NumPy array."""
        try:
            return np.array([(point['x'], point['y']) for point in polygon], np.int32).reshape((-1, 1, 2))
        except Exception as e:
            CompareRegion.log_and_raise(logger, "Error extracting polygon points", e)


    # The points need to be inside the image :
    @staticmethod
    def points_outside_image(pts: np.ndarray, image: np.ndarray, logger: logging.Logger) -> bool:
        try:
            x_coords, y_coords = pts[:, :, 0], pts[:, :, 1]
            return (x_coords < 0).any() or (x_coords >= image.shape[1]).any() or \
                   (y_coords < 0).any() or (y_coords >= image.shape[0]).any()
        except Exception as e:
            logger.warning("Error checking points outside image bounds.")

    
    # Function to crop the Polygon:
    @staticmethod
    def crop_polygon(image: np.ndarray, pts: np.ndarray, logger: logging.Logger, Name:str) -> np.ndarray:
        """Crops a polygon area from the image."""
        try:
            if CompareRegion.points_outside_image(pts, image, logger):
                logger.warning(f"Polygon points are outside the image bounds of {Name}")
                x, y, w, h = cv2.boundingRect(pts)
                return np.zeros((h, w, image.shape[2]), dtype=image.dtype)
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            masked_image = cv2.bitwise_and(image, image, mask=mask)
            x, y, w, h = cv2.boundingRect(pts)
            return masked_image[y:y+h, x:x+w]
        except Exception as e:
            CompareRegion.log_and_raise(logger, "Error cropping polygon", e)

    # Function to draw the frames:-
    @staticmethod
    def draw_polygon(image: np.ndarray, pts: np.ndarray, color: Tuple[int, int, int], logger: logging.Logger) -> np.ndarray:
        """Draws a polygon on the image."""
        try:
            pts = np.array(pts, dtype=np.int32)
            if CompareRegion.points_outside_image(pts, image, logger):
                pass
            return cv2.polylines(image, [pts], isClosed=True, color=color, thickness=5)
        except Exception as e:
            CompareRegion.log_and_raise(logger, "Error drawing polygon", e)
            return image  # Fallback: return the original image
        
        
    def search_nearby_region(self, input_image: np.ndarray, src_crop: np.ndarray, pts: np.ndarray, decal_name:str, search_margin: int = 50, shift_thresh:int = 25) -> np.ndarray:
        try:
            pts = np.array(pts, dtype=np.int32)
            x_min, y_min = np.min(pts[:, 0, :], axis=0)
            x_max, y_max = np.max(pts[:, 0, :], axis=0)

            start_x = max(int(x_min - search_margin), 0)
            start_y = max(int(y_min - search_margin), 0)
            end_x = min(int(x_max + search_margin), input_image.shape[1])
            end_y = min(int(y_max + search_margin), input_image.shape[0])

            search_area = input_image[start_y:end_y, start_x:end_x]

            # Template matching
            result = cv2.matchTemplate(search_area, src_crop, cv2.TM_CCOEFF_NORMED)
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)

            # Validate match confidence
            threshold = 0.6
            if max_val < threshold:
                self.logger.info(f"No reliable match found in the search area for {decal_name}.")
                return pts, (None, None)
            match_top_left = max_loc
            match_top_left = (match_top_left[0] + start_x, match_top_left[1] + start_y)
            new_pts = pts - np.array([x_min, y_min]) + np.array([match_top_left[0], match_top_left[1]])
            
            # Validate match using feature matching
            orb = cv2.ORB_create()
            keypoints1, descriptors1 = orb.detectAndCompute(src_crop, None)
            matched_region = search_area[
                match_top_left[1] - start_y:match_top_left[1] - start_y + src_crop.shape[0],
                match_top_left[0] - start_x:match_top_left[0] - start_x + src_crop.shape[1],
            ]
            keypoints2, descriptors2 = orb.detectAndCompute(matched_region, None)
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(descriptors1, descriptors2)
            good_matches = [m for m in matches if m.distance < 50]
            if len(good_matches) < 10:
                self.logger.info(f"Insufficient feature matches for reliable detection for {decal_name}.")
                return pts, (None, None)
            original_centroid = np.mean(pts[:, 0, :], axis=0)
            new_centroid = np.mean(new_pts[:, 0, :], axis=0)
            shift_vector = (int(new_centroid[0] - original_centroid[0]), int(new_centroid[1] - original_centroid[1]))
            # if abs(shift_vector[0]) > shift_thresh or abs(shift_vector[1] > shift_thresh):
            #     return pts , (None, None)
            return new_pts, shift_vector
        except Exception as e:
            self.logger.error(f"Error in search_nearby_region: {e}")
            return pts, (None, None)


    # Function to convert the Points 
    def convert_new_points_to_old_format(self, new_pts: np.ndarray) -> list:
        """
        Converts points in NumPy array format [[[x1, y1]], [[x2, y2]], ...] to [{'x': x1, 'y': y1}, {'x': x2, 'y': y2}, ...].
        Args:
            new_pts (np.ndarray): NumPy array of points in the format [[[x1, y1]], [[x2, y2]], ...].
        Returns:
            list: List of dictionaries in the format [{'x': x1, 'y': y1}, {'x': x2, 'y': y2}, ...].
        """
        return [{"x": int(pt[0][0]), "y": int(pt[0][1])} for pt in new_pts]
    
    
    # Updated function to take datafrom the decal master:
    def compare_roi(self, source_data: Dict[str, Any], other_sources, input_image: np.ndarray, frame_name: str) -> Dict[str, Union[str, bytes, List[Dict[str, Any]]]]:
        try:
            src_img_path = os.path.join(self.source_path, "source", source_data['src_path'])
            label_data_path = os.path.join(self.source_path, "datasets", "label_master.json")
            src_img, label_data = None, None
            try:
                src_img = self.load_image(src_img_path, self.logger)
                with open(label_data_path, 'r') as label_file:
                    label_data = json.load(label_file)
            except FileNotFoundError as e:
                raise ValueError(f"Missing required file: {e.filename}")
            except json.JSONDecodeError:
                raise ValueError(f"Error parsing label_master.json at {label_data_path}")
            detections, missing_count = [], 0
            other_src= []
            for region in source_data["annotations"]:
                decal_name = region["label"]
                # Find matching label from label_data
                matching_label = next((item for item in label_data if item["label"] == decal_name), None)
                if not matching_label:
                    raise ValueError(f"No matching label found for '{decal_name}'. Exiting process.")
                
                # Main Function:
                decal_name = region["label"]

                # For WheelLoad Only:
                other_src = self.get_other_masters(other_sources, decal_name)

                # Function to do the Crop:
                pts = self.get_polygon_points(region["points"], self.logger)
                source_crop = self.crop_polygon(src_img, pts, self.logger, "Source")
                
                # Function to Exactly search:
                new_pts, _shift = self.search_nearby_region(input_image, source_crop, pts, decal_name)
                  
                # Cropp from the target:
                target_crop = self.crop_polygon(input_image, new_pts, self.logger, "Input")
                similarity, message, _ = self.decal_verifier.check_decals(source_crop, other_src, target_crop, input_image, matching_label, decal_name)
                detection_status = similarity >= self.threshold
                new_points = self.convert_new_points_to_old_format(new_pts)
                detections.append({
                    "label": region["label"],
                    "points": new_points,
                    "status": detection_status,
                    "score": similarity,
                    "label_id": matching_label['label_id'],
                    "message": message
                })
                if not detection_status:
                    missing_count += 1
            self.draw_detections_on_image(detections, input_image)
            return self.generate_output(detections, input_image, missing_count, frame_name)
        except Exception as e:
            self.log_and_raise(self.logger, "Error in compare_roi", e)
            return {"error": str(e)}

    
    # Draws polygons on the target image based on detection results. :
    def draw_detections_on_image(self, detections: List[Dict[str, Any]], image: np.ndarray) -> None:
        try:
            for idx, region in enumerate(detections):
                pts = self.get_polygon_points(region["points"], self.logger)
                color = (0, 255, 0) if detections[idx]["status"] else (0, 0, 255)
                self.draw_polygon(image, pts, color, self.logger)
        except Exception as e:
            self.log_and_raise(self.logger, "Error drawing detections on image", e)

    
    # Function format the output:
    def generate_output(self, detections: List[Dict[str, Any]], target_img: np.ndarray, missing_count: int, frame_name:str) -> Dict[str, Union[bytes, List[Dict[str, Any]]]]:
        try:
            total_detections = len(detections)
            overall_score = (total_detections - missing_count) / total_detections if total_detections > 0 else 0
            _, img_encoded = cv2.imencode('.jpg', target_img)
            result =  {
                "image": np.array(img_encoded).tobytes(),
                "result": detections,
                "overall_score": overall_score,
                "slice":frame_name
            }
            if target_img is not None:
                return result, target_img
            else:
                return result, None
        except Exception as e:
            self.log_and_raise(self.logger, "Error generating output", e)

    # Function to get the crops from other sources:
    def get_other_masters(self, other_sources:list[dict], decal_name:str):
        try:
            other_croppes = []
            for beta in other_sources:
                other_src = os.path.join(self.source_path, "source", beta['src_path'])
                other_img = self.load_image(other_src, self.logger)
                filter_data = [d for d in beta["annotations"] if d.get("label")==decal_name]
                for data in filter_data:
                    pts = self.get_polygon_points(data["points"], self.logger)
                    source_crop = self.crop_polygon(other_img, pts, self.logger, "Source")
                    other_croppes.append(source_crop)
            return other_croppes
        except Exception as e:
            self.logger.info(f"Error Getting Other Sources:{str(e)}")
            return []
        
           
           

