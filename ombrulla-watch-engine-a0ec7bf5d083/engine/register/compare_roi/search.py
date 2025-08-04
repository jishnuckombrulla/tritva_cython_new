import cv2
import numpy as np
from engine.logger import WatchLogger

class FeatureBasedLocalizer:
    
    def __init__(self):
        
        self.logger = WatchLogger.get_logger()
        
    def search_nearby_region(self, input_image: np.ndarray, src_crop: np.ndarray, pts: np.ndarray, search_margin: int = 100) -> tuple:
        """
        Aligns the bounding box (rectangle) and computes the shift vector for its centroid.
        Args:
            input_image (np.ndarray): The larger image where the source is to be localized.
            src_crop (np.ndarray): The cropped region of the source template.
            pts (np.ndarray): 4 points defining the bounding box of the source.
            search_margin (int): Margin around the search area to increase localization robustness.
        Returns:
            tuple: (new_pts, shift_vector)
                - new_pts: Updated bounding box coordinates of the localized region.
                - shift_vector: Translation vector of the bounding box centroid.
        """
        try:
            # Ensure points are in integer format
            pts = np.array(pts, dtype=np.float32)

            # Calculate the bounding box coordinates
            x_min, y_min = np.min(pts[:, 0, :], axis=0)
            x_max, y_max = np.max(pts[:, 0, :], axis=0)

            # Define the search region
            start_x = max(int(x_min - search_margin), 0)
            start_y = max(int(y_min - search_margin), 0)
            end_x = min(int(x_max + search_margin), input_image.shape[1])
            end_y = min(int(y_max + search_margin), input_image.shape[0])

            search_area = input_image[start_y:end_y, start_x:end_x]

            # Feature matching
            orb = cv2.ORB_create()
            keypoints1, descriptors1 = orb.detectAndCompute(src_crop, None)
            keypoints2, descriptors2 = orb.detectAndCompute(search_area, None)

            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(descriptors1, descriptors2)
            good_matches = [m for m in matches if m.distance < 50]

            if len(good_matches) < 20:
                self.logger.info("Insufficient feature matches for reliable detection.")
                return pts, (None, None)

            # Extract points from matches
            src_pts = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

            # Compute homography
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if H is None:
                self.logger.info("Failed to compute homography.")
                return pts, (None, None)

            # Transform the bounding box points
            transformed_pts = cv2.perspectiveTransform(pts, H)

            # Calculate centroid shift
            original_centroid = np.mean(pts[:, 0, :], axis=0)
            new_centroid = np.mean(transformed_pts[:, 0, :], axis=0)
            shift_vector = (int(new_centroid[0] - original_centroid[0]), int(new_centroid[1] - original_centroid[1]))

            # Calculate new bounding box
            transformed_pts = np.int32(transformed_pts)
            x_min_new, y_min_new = np.min(transformed_pts[:, 0, :], axis=0)
            x_max_new, y_max_new = np.max(transformed_pts[:, 0, :], axis=0)
            new_pts = np.array([
                [[x_min_new, y_min_new]],
                [[x_max_new, y_min_new]],
                [[x_max_new, y_max_new]],
                [[x_min_new, y_max_new]]
            ], dtype=np.int32)
            return new_pts, shift_vector
        except Exception as e:
            self.logger(f"Error in search_nearby_region: {e}")
            return pts, (None, None)
