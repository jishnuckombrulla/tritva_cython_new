# Importing the Modules:
from engine.logger import WatchLogger

# Importing the Packages:
import numpy as np
import cv2 as cv
import time


class ObjectDetector:

    def __init__(self):
        self.logger = WatchLogger.get_logger()

    # Function to convert image to grey:
    def _convert_grey(self, image:np.ndarray):
        try:
            grey_image = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            return grey_image
        except Exception as e:
            self.logger.error("Error converting image to grey scale")
            return None
    
    # Template Matching:
    def _template_matcher(self, template_image:np.ndarray, input_image:np.ndarray):
        try:
            template_grey = self._convert_grey(template_image)
            input_grey = self._convert_grey(input_image)
            result = cv.matchTemplate(input_grey, template_grey, cv.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv.minMaxLoc(result)
            return result, max_loc
        except Exception as e:
            self.logger.error("Error in template matching .")
            return None
    
    # Fuction to find the Matching area:
    def _find_match_area(self,  max_location,   template_shape:tuple, input_image_shape:tuple, margine = 1000):
        try:
            template_height, template_width = template_shape
            start_x = max(max_location[0]- margine, 0)
            start_y = max(max_location[1]- margine, 0)
            end_x = min(max_location[0]+template_width + margine, input_image_shape[1])
            end_y = min(max_location[1]+template_height + margine, input_image_shape[0])
            return start_x, start_y, end_x, end_y
        except Exception as e:
            self.logger.error("Error when cropping the object")
            return None

    # Function to do the image cropping:
    def _crop_image(self, image:np.ndarray, coordinates:tuple):
        start_x, start_y, end_x, end_y = coordinates
        image = image[start_y:end_y, start_x:end_x]
        return image 

    # Function to do the Object Detection:
    def object_detector(self, template:np.ndarray, input_image:np.ndarray):
        try:
            start_time = time.time()
            result, location =  self._template_matcher(template, input_image)
            coordinates = self._find_match_area(location, template.shape[:2], input_image.shape[:2])
            cropped_image:np.ndarray = self._crop_image(input_image, coordinates)
            self.logger.info(f"Template Matcher completed in {time.time()-start_time:.2f} seconds")
            return cropped_image
        except Exception as e:
            self.logger.error("Object Detection Failed.")
            return None
        

