# Importing the Pacakges: 
import cv2
import numpy as np 
 
from engine.logger import WatchLogger

class MergingNearbyPixels:
    
    def __init__(self):
        self.logger = WatchLogger.get_logger()


    # Extracts contours and generates bounding boxes:
    def get_filtered_contours(self, binary_image, min_pixel_ratio=0.001):
        try:
            if not isinstance(binary_image, np.ndarray):
                self.logger.error("Input binary_image should be a NumPy array.")
                return []
            # Convert to grayscale if needed
            if len(binary_image.shape) == 3:
                binary_image = cv2.cvtColor(binary_image, cv2.COLOR_BGR2GRAY)
            # Find contours
            contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            image_area = binary_image.shape[0] * binary_image.shape[1]
            min_pixel_count = int(image_area * min_pixel_ratio)
            # Filter contours based on pixel count
            filtered_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_pixel_count]
            # Generate bounding boxes
            contours_bounding_boxes = [cv2.boundingRect(contour) for contour in filtered_contours]
            return contours_bounding_boxes
        except Exception as e:
            self.logger.error(f"Error in get_filtered_contours: {e}")
            return []
    

    # Removes boxes fully contained within another box:
    def remove_fully_intersected_boxes(self, bounding_boxes):
        try:
            to_remove = []
            for i, box1 in enumerate(bounding_boxes):
                for j, box2 in enumerate(bounding_boxes):
                    if i != j:
                        if box1[0] >= box2[0] and box1[1] >= box2[1] and box1[0] + box1[2] <= box2[0] + box2[2] and box1[1] + box1[3] <= box2[1] + box2[3]:
                            to_remove.append(i)
                            break
            # Remove fully intersected boxes
            bounding_boxes = [box for idx, box in enumerate(bounding_boxes) if idx not in to_remove]
            return bounding_boxes
        except Exception as e:
            self.logger.error(f"Error in remove_fully_intersected_boxes: {e}")
            return bounding_boxes
    

    # Groups bounding boxes based on threshold distance
    def group_nearby_boxes(self, bounding_boxes, threshold):
        try:
            grouped_boxes = []
            while bounding_boxes:
                current_box = bounding_boxes.pop(0)
                current_group = [current_box]
                i = 0
                while i < len(current_group):
                    j = 0
                    while j < len(bounding_boxes):
                        for point in [(current_box[0], current_box[1]), (current_box[0] + current_box[2], current_box[1] + current_box[3])]:
                            for compare_point in [(bounding_boxes[j][0], bounding_boxes[j][1]), (bounding_boxes[j][0] + bounding_boxes[j][2], bounding_boxes[j][1] + bounding_boxes[j][3])]:
                                distance = np.hypot(point[0] - compare_point[0], point[1] - compare_point[1])
                                if distance < threshold:
                                    current_group.append(bounding_boxes.pop(j))
                                    break
                            else:
                                continue
                            break
                        else:
                            j += 1
                    i += 1
                grouped_boxes.append(current_group)
            return grouped_boxes
        except Exception as e:
            self.logger.error(f"Error in group_nearby_boxes: {e}")
            return []
    
    
    # Converts grouped boxes to desired format with area threshold filtering
    def convert_to_desired_format(self, grouped_boxes, min_area_threshold):
        try:
            formatted_boxes = []
            for group in grouped_boxes:
                all_points = [point for box in group for point in [(box[0], box[1]), (box[0] + box[2], box[1] + box[3])]]
                x_values = [p[0] for p in all_points]
                y_values = [p[1] for p in all_points]
                min_x, max_x = min(x_values), max(x_values)
                min_y, max_y = min(y_values), max(y_values)
                area = (max_x - min_x) * (max_y - min_y)
                if area > min_area_threshold:  # Filter by area
                    formatted_boxes.append([min_x, min_y, max_x - min_x, max_y - min_y])
            return formatted_boxes
        except Exception as e:
            self.logger.error(f"Error in convert_to_desired_format: {e}")
            return []

    # Function to Group the Pixels:
    def grouping_nearby_pixels(self, binary_image, dis_threshold=None, min_area_threshold=None):
        try:
            # Assign default values if arguments are None
            if dis_threshold is None:
                dis_threshold = 5
            if min_area_threshold is None:
                min_area_threshold = 10
            contours_bounding_boxes = self.get_filtered_contours(binary_image)
            if not contours_bounding_boxes:
                return []
            bounding_boxes = self.remove_fully_intersected_boxes(contours_bounding_boxes)
            grouped_boxes = self.group_nearby_boxes(bounding_boxes, dis_threshold)
            merged_boxes = self.convert_to_desired_format(grouped_boxes, min_area_threshold)
            return merged_boxes
        except Exception as e:
            self.logger.error(f"Error in grouping_nearby_pixels: {e}")
            return []