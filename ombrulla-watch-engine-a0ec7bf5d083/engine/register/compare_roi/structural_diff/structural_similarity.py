# Function for watch logger:
from engine.logger import WatchLogger
from .localsation import Localisation


# Importing necessary modules
import os 
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim



class StructuralDifference:
    
    def __init__(self):
        self.logger = WatchLogger.get_logger()
        self.localiser = Localisation()
    
    
    """Public method to compute the structural similarity score between two images."""
    def get_difference(self, reference_image: np.ndarray, input_image: np.ndarray, source_image: np.ndarray=None):
        try:
            # Calculate structural similarity and the difference image
            if reference_image.shape != input_image.shape:
                input_image = self.__resize_to_match(reference_image, input_image)
            gray_image1 = self._to_grayscale(reference_image)
            gray_image2 = self._to_grayscale(input_image)
            score, diff = ssim(gray_image1, gray_image2, full=True, win_size=7)
            diff = (diff * 255).astype("uint8")
            diff_inverted = 255 - diff
            # Threshold the difference image
            threshold_value = 50  # Adjust based on your SSIM difference intensity
            _, diff_binary = cv.threshold(diff_inverted, threshold_value, 255, cv.THRESH_BINARY)
            out, boxes = self.localiser.process_contours(input_image, diff_binary)
            return score, []  
        except Exception as e:
            self.logger.error(f"Error in structural_difference: {str(e)}")
            return False, 0.0  # Return False and 0.0 similarity in case of an error
        

    
    
    """Convert an image to grayscale, only if it's not already grayscale."""
    @staticmethod
    def _to_grayscale(image: np.ndarray) -> np.ndarray:
        # Check if the image has 3 channels (BGR), then convert to grayscale
        if len(image.shape) == 3 and image.shape[2] == 3:
            return cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        # If it's already a single-channel image, return it as is
        elif len(image.shape) == 2:
            return image
        else:
            raise ValueError("Input image format not supported.")
    
    def __resize_to_match(self, img1: np.ndarray, img2: np.ndarray, tolerance: int = 50):
        """
        Resize img2 to match the dimensions of img1 if the size difference is within a tolerance.
        Parameters:
            img1 (np.ndarray): Reference image.
            img2 (np.ndarray): Image to resize.
            tolerance (int): Maximum allowable size difference in pixels.
        Returns:
            np.ndarray: Resized img2 if within tolerance, else raises a ValueError.
        """
        height_diff = abs(img1.shape[0] - img2.shape[0])
        width_diff = abs(img1.shape[1] - img2.shape[1])
        channel_diff = abs(img1.shape[2] - img2.shape[2]) if len(img1.shape) == 3 and len(img2.shape) == 3 else 0
        if height_diff <= tolerance and width_diff <= tolerance and channel_diff == 0:
            return cv.resize(img2, (img1.shape[1], img1.shape[0]))
        else:
            raise ValueError("Images differ significantly in dimensions or channels and cannot be resized.")
        
        

    """Compute the absolute difference between two images and localize differences."""
    def __find_and_localize_difference(self, img1: np.ndarray, img2: np.ndarray, threshold: int = 30):
        try:
            # if img1.shape != img2.shape:
            #     img2 = self.__resize_to_match(img1, img2)
            diff = cv.absdiff(img1, img2)
            gray_diff = self._to_grayscale(diff)
            _, diff_mask = cv.threshold(gray_diff, threshold, 255, cv.THRESH_BINARY)
            contours, _ = cv.findContours(diff_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            localized_img = img2.copy()
            for contour in contours:
                x, y, w, h = cv.boundingRect(contour)
                cv.rectangle(localized_img, (x, y), (x + w, y + h), (0, 0, 255), 2)
            return diff_mask, localized_img
        except Exception as e:
            self.logger.error(f"Error in find_and_localize_difference: {str(e)}")
            return None, None

    """Find contours in a binary image."""
    @staticmethod
    def _find_contours(thresh: np.ndarray):
        contours, _ = cv.findContours(thresh.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        # Check if no contours are found
        if len(contours) == 0:
            return []  # Return an empty list if no contours are found
        return contours[0] if len(contours) == 1 else contours

    """Apply fuzzy thresholding to a difference image."""
    def __apply_fuzz_threshold(self, diff_image: np.ndarray, fuzz_percentage: int):
        try:
            norm_diff = cv.normalize(diff_image, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
            fuzz_value = int(fuzz_percentage * 255 / 100)
            _, thresh_image = cv.threshold(norm_diff, fuzz_value, 255, cv.THRESH_BINARY_INV)
            return thresh_image
        except Exception as e:
            self.logger.error(f"Error in apply_fuzz_threshold: {str(e)}")
            return None

    """Scale contours from input image size to source image size."""
    def __scale_contours_to_source(self, contours, input_image: np.ndarray, source_image: np.ndarray):
        scale_x = source_image.shape[1] / float(input_image.shape[1])
        scale_y = source_image.shape[0] / float(input_image.shape[0])
        scaled_boxes = []
        for c in contours:
            area = cv.contourArea(c)
            if area > 40:
                x, y, w, h = cv.boundingRect(c)
                scaled_boxes.append((
                    int(x * scale_x), int(y * scale_y), 
                    int(w * scale_x), int(h * scale_y)
                ))
        return scaled_boxes

    """Draw bounding boxes on the given image."""
    def __draw_boxes_on_image(self, image: np.ndarray, boxes: list, color=(0, 255, 0), thickness=2):
        image_with_boxes = image.copy()
        for (x, y, w, h) in boxes:
            top_left = (x, y)
            bottom_right = (x + w, y + h)
            cv.rectangle(image_with_boxes, top_left, bottom_right, color, thickness)
        self.logger.info("Image with bounding boxes drawn")
        return image_with_boxes

    """Display an image in a new window (for visualization)."""
    def _show_image(self, window_name: str, image: np.ndarray):
        cv.imshow(window_name, cv.resize(image, (700,700)))
        cv.waitKey(0)
        cv.destroyAllWindows()

    
    # Plotting the IMages:
    def plot_images(self, images_with_titles):
        num_images = len(images_with_titles)
        cols = 3  # Number of columns in the grid
        rows = (num_images + cols - 1) // cols  # Calculate rows needed for the grid
        plt.figure(figsize=(10, 5 * rows))  # Adjust figure size based on rows
        for i, (title, image) in enumerate(images_with_titles):
            plt.subplot(rows, cols, i + 1)
            if len(image.shape) == 2:  # Grayscale
                plt.imshow(image, cmap='gray')
            else:
                plt.imshow(cv.cvtColor(image, cv.COLOR_BGR2RGB))
            plt.title(title)
            plt.axis('off')  # Turn off axis
        plt.tight_layout()
        plt.show()
    
    # Function to draw box:
    def draw_merged_boxes(self, output_image, binary_image, closeness_threshold=20, min_area=50, edge_margin=5):
        contours, _ = cv.findContours(binary_image, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        bounding_boxes = [cv.boundingRect(c) for c in contours]
        image_height, image_width = binary_image.shape[:2]
        bounding_boxes = [
            (x, y, w, h)
            for (x, y, w, h) in bounding_boxes
            if x > edge_margin and y > edge_margin and x + w < image_width - edge_margin and y + h < image_height - edge_margin
        ]
        bounding_boxes = [(x, y, w, h) for (x, y, w, h) in bounding_boxes if w * h >= min_area]
        merged_boxes = []
        while bounding_boxes:
            x, y, w, h = bounding_boxes.pop(0)
            merged = False
            for i, (mx, my, mw, mh) in enumerate(merged_boxes):
                if (abs(x - mx) <= closeness_threshold and abs(y - my) <= closeness_threshold) or \
                (abs(x + w - (mx + mw)) <= closeness_threshold and abs(y + h - (my + mh)) <= closeness_threshold):
                    new_x = min(x, mx)
                    new_y = min(y, my)
                    new_w = max(x + w, mx + mw) - new_x
                    new_h = max(y + h, my + mh) - new_y
                    merged_boxes[i] = (new_x, new_y, new_w, new_h)
                    merged = True
                    break
            if not merged:
                merged_boxes.append((x, y, w, h))
        for (x, y, w, h) in merged_boxes:
            cv.rectangle(output_image, (x, y), (x + w, y + h), (0, 0, 255), 2)
        return output_image
