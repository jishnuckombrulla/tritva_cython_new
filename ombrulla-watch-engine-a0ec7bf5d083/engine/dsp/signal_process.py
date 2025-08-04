# The System PATH:
import cv2
import numpy as np

# Importing the DSP Core Inputs:
from .filters import Filters
from .bounding_box import MergingNearbyPixels
from engine.logger import WatchLogger

# Creating the instance:
filter = Filters()
merge_pixels = MergingNearbyPixels()


# Class to do the Signal Processing:
class SignalProcess:
    
    def __init__(self, distance_thres: int=None, area_thresh: int=None, filters=None):
        self.logger = WatchLogger.get_logger()
        try:
            self.distance_thres = distance_thres
            self.area_thresh = area_thresh
            self.filters_lst = filters if filters else ['dilation', 'erosion', 'logical_or', 'remove_singularity', 'highlight_variance', 'remove_small_white_pixels']
            self.logger.info(f"Filters use in DSP: {self.filters_lst}")
        except ValueError as e:
            self.logger.error(f"Initialization error: {str(e)}")
            raise  # Re-raise the exception after logging
        except Exception as e:
            self.logger.error(f"Unexpected error during initialization: {str(e)}")
            raise  # Re-raise any other unexpected exceptions

    @staticmethod
    def _show(img:np.ndarray, name:str):
        cv2.imshow(name, cv2.resize(img, (700,700)))
        cv2.waitKey(0)

    # The main function to process the signals:
    def process_signals(self, input_image:np.ndarray, refrence_image:np.ndarray, show=False):
        if input_image is None:
            self.logger.error("Missing required argument: 'input_image'")
        if refrence_image is None:
            self.logger.error("Missing required argument: 'kernel'")
        # Initialize variables:
        dilation_img = None
        ersosion_img = None
        result_image = None
        for filter_name in self.filters_lst:
            try:
                if filter_name == 'dilation':
                    if input_image is not None and refrence_image is not None:
                        dilation_img = filter.dialate_filter(input_image, refrence_image)
                        if show:
                            self._show(dilation_img, 'dilation')
                elif filter_name == 'erosion':
                    if input_image is not None and refrence_image is not None:
                        ersosion_img = filter.errosion_filters(input_image, refrence_image)
                        if show:
                            self._show(ersosion_img, 'erosion')
                elif filter_name == 'logical_or':
                    if dilation_img is not None and ersosion_img is not None:
                        result_image = filter.logical_or(dilation_img, ersosion_img)
                        if show:
                            self._show(result_image, 'logical_or')
                elif filter_name == 'remove_singularity':
                    if result_image is not None:
                        result_image = filter.remove_singularity(result_image)
                        if show:
                            self._show(result_image, 'remove_singularity')
                elif filter_name == 'highlight_variance':
                    if result_image is not None:
                        variances_normalized, result_image = filter.higlight_varience(result_image)
                        if show:
                            self._show(result_image, 'highlight_variance')
                elif filter_name == 'remove_small_white_pixels':
                    if result_image is not None:
                        result_image = filter.remove_small_white_pixels(result_image)
                        if show:    
                            self._show(result_image, 'remove_small_white_pixels')
            except Exception as e:
                self.logger.error(f"Error applying filter '{filter_name}': {str(e)}")
        try:
            signal_boxes = merge_pixels.grouping_nearby_pixels(result_image, dis_threshold=self.distance_thres, min_area_threshold=self.area_thresh)
        except Exception as e:
            self.logger.error(f"Error in grouping nearby pixels: {str(e)}")        
        try:
            binary_image = cv2.resize(result_image, (640, 480))
        except Exception as e:
            self.logger.error(f"Error resizing image: {str(e)}")        
        return binary_image, signal_boxes


