from engine.logger import WatchLogger

import cv2 as cv
import numpy as np




class Localisation:
    
    def __init__(self):
        self.logger = WatchLogger.get_logger()
    
    
    # Filter Contour:
    def filter_edge_contours(self, bounding_boxes, image_shape, edge_margin=5):
        """
        Remove bounding boxes that are too close to the edges of the image.
        Parameters:
            bounding_boxes (list of tuple): List of (x, y, w, h) bounding boxes.
            image_shape (tuple): Shape of the image as (height, width).
            edge_margin (int): Margin to ignore bounding boxes near the edges.
        Returns:
            list of tuple: Filtered bounding boxes.
        """
        image_height, image_width = image_shape
        return [
            (x, y, w, h)
            for (x, y, w, h) in bounding_boxes
            if x > edge_margin and y > edge_margin and x + w < image_width - edge_margin and y + h < image_height - edge_margin
        ]

    # Function to filter Small Contour:
    def filter_small_contours(self, bounding_boxes, min_area=50, min_aspect_ratio=0.2):
        """
        Remove bounding boxes that are too small or too thin.
        Parameters:
            bounding_boxes (list of tuple): List of (x, y, w, h) bounding boxes.
            min_area (int): Minimum area for a box to be considered valid.
            min_aspect_ratio (float): Minimum aspect ratio (width/height) for valid boxes.
        Returns:
            list of tuple: Filtered bounding boxes.
        """
        return [
            (x, y, w, h)
            for (x, y, w, h) in bounding_boxes
            if w * h >= min_area and min(w / h, h / w) >= min_aspect_ratio
        ]


    # Merge close contoures:
    def merge_close_boxes(self, bounding_boxes, closeness_threshold=20):
        """
        Merge bounding boxes that are close to each other.
        Parameters:
            bounding_boxes (list of tuple): List of (x, y, w, h) bounding boxes.
            closeness_threshold (int): Maximum distance to consider for merging.
        Returns:
            list of tuple: Merged bounding boxes.
        """
        merged_boxes = []
        while bounding_boxes:
            x, y, w, h = bounding_boxes.pop(0)
            merged = False
            for i, (mx, my, mw, mh) in enumerate(merged_boxes):
                if (
                    abs(x - mx) <= closeness_threshold
                    and abs(y - my) <= closeness_threshold
                ) or (
                    abs(x + w - (mx + mw)) <= closeness_threshold
                    and abs(y + h - (my + mh)) <= closeness_threshold
                ):
                    # Merge the boxes
                    new_x = min(x, mx)
                    new_y = min(y, my)
                    new_w = max(x + w, mx + mw) - new_x
                    new_h = max(y + h, my + mh) - new_y
                    merged_boxes[i] = (new_x, new_y, new_w, new_h)
                    merged = True
                    break
            if not merged:
                merged_boxes.append((x, y, w, h))
        return merged_boxes


    # Function to draw boxes:
    def draw_bounding_boxes(self, output_image, bounding_boxes):
        """
        Draw bounding boxes on a copy of the binary image.
        Parameters:
            binary_image (np.ndarray): Input binary image.
            bounding_boxes (list of tuple): List of (x, y, w, h) bounding boxes.
        Returns:
            np.ndarray: Image with bounding boxes drawn.
        """
        for (x, y, w, h) in bounding_boxes:
            cv.rectangle(output_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        return output_image
    
    
    # Main function to process:
    def process_contours(self, output:np.ndarray, binary_image:np.ndarray, 
                         edge_margin=5, min_area=100, min_aspect_ratio=0.2, closeness_threshold=10):
        """
        Process contours in the binary image to filter and merge bounding boxes.
        Parameters:
            binary_image (np.ndarray): Input binary image.
            edge_margin (int): Margin to ignore bounding boxes near the edges.
            min_area (int): Minimum area for a box to be considered valid.
            min_aspect_ratio (float): Minimum aspect ratio (width/height) for valid boxes.
            closeness_threshold (int): Maximum distance to consider for merging boxes.
        Returns:
            np.ndarray: Image with merged bounding boxes drawn.
        """
        contours, _ = cv.findContours(binary_image, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        bounding_boxes = [cv.boundingRect(c) for c in contours]
        bounding_boxes = self.filter_edge_contours(bounding_boxes, binary_image.shape, edge_margin)
        bounding_boxes = self.filter_small_contours(bounding_boxes, min_area, min_aspect_ratio)
        bounding_boxes = self.merge_close_boxes(bounding_boxes, closeness_threshold)
        return self.draw_bounding_boxes(output, bounding_boxes), bounding_boxes



    # Function to localise white pixels:
    def localize_white_pixels(self, image:np.ndarray, min_area:int = 50):
        blurred_image = cv.GaussianBlur(image, (5, 5), 0)
        binary_image = cv.adaptiveThreshold(blurred_image, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 11, 2)
        contours, _ = cv.findContours(binary_image, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        large_contours = [cnt for cnt in contours if cv.contourArea(cnt) > min_area]
        mask = np.zeros_like(image)
        cv.drawContours(mask, large_contours, -1, (255), thickness=cv.FILLED)
        localized_image = cv.bitwise_and(image, image, mask=mask)
        return binary_image
    
    
    # Function to localise anomalies:
    def localize_anomalies_hsv(self, source_image: np.ndarray, input_image: np.ndarray, lower_diff=30, upper_diff=255):
        # Ensure that the input images are 3-channel (BGR)
        if len(source_image.shape) != 3 or source_image.shape[2] != 3:
            raise ValueError("Source image must be a 3-channel (BGR) image.")
        if len(input_image.shape) != 3 or input_image.shape[2] != 3:
            raise ValueError("Input image must be a 3-channel (BGR) image.")
        # Convert the images from BGR to HSV
        source_hsv = cv.cvtColor(source_image, cv.COLOR_BGR2HSV)
        input_hsv = cv.cvtColor(input_image, cv.COLOR_BGR2HSV)
        # Compute absolute difference in HSV channels
        diff = cv.absdiff(source_hsv, input_hsv)
        h_diff, s_diff, v_diff = cv.split(diff)
        # Threshold each channel to detect significant differences
        _, h_thresh = cv.threshold(h_diff, lower_diff, upper_diff, cv.THRESH_BINARY)
        _, s_thresh = cv.threshold(s_diff, lower_diff, upper_diff, cv.THRESH_BINARY)
        _, v_thresh = cv.threshold(v_diff, lower_diff, upper_diff, cv.THRESH_BINARY)
        # Combine the thresholded channels into one mask
        combined_mask = cv.bitwise_or(h_thresh, s_thresh)
        combined_mask = cv.bitwise_or(combined_mask, v_thresh)
        # Ensure combined mask is single-channel (8-bit grayscale)
        if len(combined_mask.shape) != 2:  # Ensure single-channel
            print("Combined mask has more than one channel, converting to single-channel...")
            combined_mask = cv.cvtColor(combined_mask, cv.COLOR_BGR2GRAY)
        contours, _ = cv.findContours(combined_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        min_area = 50  # Adjust this value based on your needs
        large_contours = [cnt for cnt in contours if cv.contourArea(cnt) > min_area]
        anomaly_mask = np.zeros_like(combined_mask)
        cv.drawContours(anomaly_mask, large_contours, -1, (255), thickness=cv.FILLED)
        # Apply the anomaly mask to the input image to extract the localized anomalies
        localized_anomalies = cv.bitwise_and(input_image, input_image, mask=anomaly_mask)
        return anomaly_mask



