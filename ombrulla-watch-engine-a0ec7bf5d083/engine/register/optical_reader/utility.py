
# Importing the Packages:
import re
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from typing import List

from engine.logger import WatchLogger


logger = WatchLogger.get_logger()


# Function to convert the box to x,y,w,h
def convert_to_xywh(boxes):
    try:
        xywh_boxes = []
        for box in boxes:
            # Extract the x and y coordinates from the box (which has 4 points)
            x_coords = box[:, 0]
            y_coords = box[:, 1]
            # Get the top-left corner (x, y)
            x_min = int(np.min(x_coords))
            y_min = int(np.min(y_coords))
            # Calculate the width and height
            w = int(np.max(x_coords) - x_min)
            h = int(np.max(y_coords) - y_min)
            # Append the (x, y, w, h) format
            xywh_boxes.append((x_min, y_min, w, h))
        return xywh_boxes
    except Exception as e:
        logger.error(f"Error converting boxes to xywh format highlight : {str(e)}")


# Function to draw the bounding box:
def __draw_bounding_boxes(image:np.array, boxes:list, color=(0, 255, 0), thickness=2):
    try:
        for box in boxes:
            x, y, w, h = box
            cv.rectangle(image, (x, y), (x + w, y + h), color, thickness)
        return image
    except Exception as e:
        logger.error(f"Error drawing bounding boxes: {str(e)}")


# Function to do the over
def __overlap_or_adjacent(box1, box2, threshold=10):
    try:
        # Unpack the box coordinates
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        # Calculate the bounding box corners
        x1_max, y1_max = x1 + w1, y1 + h1
        x2_max, y2_max = x2 + w2, y2 + h2
        # Check if the boxes overlap or are adjacent within the threshold
        if (x1 <= x2_max + threshold and x1_max + threshold >= x2 and
            y1 <= y2_max + threshold and y1_max + threshold >= y2):
            return True
        return False
    except Exception as e:
        logger.error(f"Error checking overlap or adjacency: {str(e)}")


# Function to merge box:
def __merge_boxes(box1, box2):
    try:
        # Unpack the box coordinates
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        # Calculate the new merged box coordinates
        x_min = min(x1, x2)
        y_min = min(y1, y2)
        x_max = max(x1 + w1, x2 + w2)
        y_max = max(y1 + h1, y2 + h2)
        # Return the new merged box in (x, y, w, h) format
        return (x_min, y_min, x_max - x_min, y_max - y_min)
    except Exception as e:
        logger.error(f"Error merging boxes: {str(e)}")



# Function to merge adjcent boxes:
def merge_adjacent_boxes(boxes, threshold=10):
    try:
        merged_boxes = []
        while boxes:
            box = boxes.pop(0)
            merged = False
            for i in range(len(merged_boxes)):
                if __overlap_or_adjacent(box, merged_boxes[i], threshold):
                    merged_boxes[i] = __merge_boxes(box, merged_boxes[i])
                    merged = True
                    break
            if not merged:
                merged_boxes.append(box)
        return merged_boxes
    except Exception as e:
        logger.error(f"Error merging adjacent boxes: {str(e)}")
        


        
class OCRImageProcessing:
    
    def __init__(self, show_images: bool = False):
        self.show_images = show_images

    # Display the image if debugging/visualization is enabled
    def display_image(self, image: np.ndarray, title: str):
        if self.show_images:
            plt.imshow(image, cmap='gray' if len(image.shape) == 2 else None)
            plt.title(title)
            plt.show()

    
    # Main preprocessing method to return contours for OCR
    def preprocess(self, image: np.ndarray) -> List[np.ndarray]:
        # Step 1: Convert to Grayscale
        gray_image = self._to_grayscale(image)
        self.display_image(gray_image, 'Grayscale Image')

        # Step 2: Adaptive Thresholding (Primary Binarization)
        adaptive_thresh = self._adaptive_threshold(gray_image)
        self.display_image(adaptive_thresh, 'Adaptive Threshold')

        # Step 3: Find Contours Directly on Thresholded Image
        contours = self._get_contours(adaptive_thresh, 'Adaptive Thresholding')
        
        # Return contours if found; otherwise, fallback to secondary methods
        if contours:
            return contours

        # Step 4: Fallback - Morphological Closing to Connect Nearby Text
        closed = self._morphological_close(adaptive_thresh)
        contours = self._get_contours(closed, 'Morphological Closing')
        if contours:
            return contours

        # Step 5: Last Fallback - Apply Dilation to Enhance Text Regions Further
        dilated = self._dilate(closed)
        contours = self._get_contours(dilated, 'Dilation')
        return contours if contours else []  # Return final contours or empty list

    # Convert to grayscale if the image is in color
    def _to_grayscale(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            return cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        return image

    # Apply adaptive thresholding for binarization
    def _adaptive_threshold(self, image: np.ndarray) -> np.ndarray:
        # Tuned blockSize and C parameters for better contour detection
        return cv.adaptiveThreshold(
            image, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv.THRESH_BINARY_INV, blockSize=11, C=7
        )

    # Perform morphological closing to connect adjacent regions
    def _morphological_close(self, image: np.ndarray) -> np.ndarray:
        kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))  # Reduced kernel size
        return cv.morphologyEx(image, cv.MORPH_CLOSE, kernel)

    # Apply dilation to highlight remaining text regions
    def _dilate(self, image: np.ndarray) -> np.ndarray:
        kernel = cv.getStructuringElement(cv.MORPH_RECT, (2, 2))  # Smaller kernel size
        return cv.dilate(image, kernel, iterations=1)

    # Find and filter contours based on preprocessing step
    def _get_contours(self, image: np.ndarray, step_name: str) -> List[np.ndarray]:
        contours, _ = cv.findContours(image, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if contours:
            if self.show_images:
                print(f"Found {len(contours)} contours in {step_name}.")
            return contours
        else:
            if self.show_images:
                print(f"No contours found in {step_name}.")
            return []
