# Importing the Pacakges:  
import cv2
import numpy as np
from engine.logger import WatchLogger


class Filters:

    def __init__(self) -> None:
        self.logger = WatchLogger.get_logger() 

    # Function to resize or subtract:
    def resize_or_subtract(self, source_image, reference_image):
        try:
            # Get dimensions of both images
            height_ref, width_ref = reference_image.shape[:2]
            height_src, width_src = source_image.shape[:2]
            # Check size difference
            size_difference_threshold = 0.1  # Adjustable threshold
            if abs(height_ref - height_src) / height_ref < size_difference_threshold and \
               abs(width_ref - width_src) / width_ref < size_difference_threshold:
                # Resize source image to match reference image size
                source_image_resized = cv2.resize(source_image, (width_ref, height_ref))
                result = cv2.absdiff(source_image_resized, reference_image)
            else:
                # Use a moving window method for subtraction
                result = np.zeros_like(reference_image)
                window_size = (height_ref, width_ref)
                for y in range(0, height_src - window_size[0] + 1):
                    for x in range(0, width_src - window_size[1] + 1):
                        window = source_image[y:y + window_size[0], x:x + window_size[1]]
                        diff = cv2.absdiff(window, reference_image)
                        result[y:y + window_size[0], x:x + window_size[1]] = diff
            return result
        except Exception as e:
            self.logger.error(f"Error in resize_or_subtract: {str(e)}")
            raise
    
    # Helper function to convert image to grayscale
    def _convert_to_gray(self, image):
        try:
            if len(image.shape) == 3:
                return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            return image
        except Exception as e:
            self.logger.error(f"Error in _convert_to_gray: {str(e)}")
            raise

    # Function to apply dilation filter
    def dialate_filter(self, image, normal_image, dilation_thresh=30, dilation_window_size=(10, 10)):
        try:
            input_image = self._convert_to_gray(image)
            normal_image = self._convert_to_gray(normal_image)
            window = np.ones(dilation_window_size, np.uint8)
            dilated_image = cv2.dilate(input_image, window, iterations=1)
            dilated_normal_image = cv2.dilate(normal_image, window, iterations=1)
            inverted_dilated_image = cv2.bitwise_not(dilated_image)
            inverted_dilated_normal = cv2.bitwise_not(dilated_normal_image)
            difference_image = self.resize_or_subtract(inverted_dilated_image, inverted_dilated_normal)
            _, binary_image = cv2.threshold(difference_image, dilation_thresh, 255, cv2.THRESH_BINARY)
            binary_image = cv2.resize(binary_image, (image.shape[1], image.shape[0]))
            return binary_image
        except Exception as e:
            self.logger.error(f"Error in dialate_filter_v1: {str(e)}")
            raise


    # Function to apply erosion filter
    def errosion_filters(self, image, kernel_image, erosion_thresh=100, erosion_window_size=(5, 5)):
        try:
            input_image = self._convert_to_gray(image)
            kernel_image = self._convert_to_gray(kernel_image)
            window = np.ones(erosion_window_size, np.uint8)
            erroded_image = cv2.erode(input_image, window, iterations=1)
            erroded_kernel_image = cv2.erode(kernel_image, window, iterations=1)
            erroded_image_inverted = cv2.bitwise_not(erroded_image)
            erroded_kernel_inverted = cv2.bitwise_not(erroded_kernel_image)
            difference_image = self.resize_or_subtract(erroded_image_inverted, erroded_kernel_inverted)
            _, binary_image = cv2.threshold(difference_image, erosion_thresh, 255, cv2.THRESH_BINARY)
            binary_image = cv2.resize(binary_image, (image.shape[1], image.shape[0]))
            return binary_image
        except Exception as e:
            self.logger.error(f"Error in errosion_filters: {str(e)}")
            raise

    # Function to perform logical OR
    def logical_or(self, input_image_1, input_image_2):
        try:
            return np.logical_or(input_image_1, input_image_2).astype(np.uint8) * 255
        except Exception as e:
            self.logger.error(f"Error in logical_or: {str(e)}")
            raise

    # Function to remove singularity
    def remove_singularity(self, input_image):
        try:
            downsampled_image = cv2.resize(input_image, (0, 0), fx=1/8, fy=1/8)
            median_filtered_image = cv2.medianBlur(downsampled_image, 3)
            stretched_image = cv2.resize(median_filtered_image, (input_image.shape[1], input_image.shape[0]))
            return stretched_image
        except Exception as e:
            self.logger.error(f"Error in remove_singularity: {str(e)}")
            raise
    

    # Function to calculate variance and highlight
    def higlight_varience(self, input_image, block_size=(3, 3)):
        try:
            input_image_gray = self._convert_to_gray(input_image)
            variances = cv2.boxFilter(input_image_gray, -1, block_size, normalize=False, borderType=cv2.BORDER_REFLECT)
            variances = (variances ** 2) / (block_size[0] * block_size[1])
            variances_normalized = cv2.normalize(variances, None, 0, 255, cv2.NORM_MINMAX)
            _, binary_image = cv2.threshold(variances_normalized, 0, 255, cv2.THRESH_BINARY)
            binary_image_int8 = binary_image.astype(np.uint8)
            return variances_normalized, binary_image_int8
        except Exception as e:
            self.logger.error(f"Error in higlight_varience: {str(e)}")
            raise
        
    
    # Function to remove small white pixels based on area threshold
    def remove_small_white_pixels(self, binary, threshold_area=None):
        try:
            if threshold_area is None:
                threshold_area = 100
            _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            mask = np.zeros_like(labels, dtype=np.uint8)
            for i, stat in enumerate(stats):
                if stat[4] >= threshold_area:  # stat[4] is the area of the component
                    mask[labels == i] = 255
            result = cv2.bitwise_and(binary, binary, mask=mask)
            return result
        except Exception as e:
            self.logger.error(f"Error in remove_small_white_pixels: {str(e)}")
            raise