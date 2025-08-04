import cv2 as cv
import numpy as np


class TemplateLocaliser:

    def __init__(self):
        self.margine = 50
        self.method = cv.TM_CCOEFF_NORMED


    def localise_object(self, source_image:np.ndarray, input_image:np.ndarray):
        source_grey = cv.cvtColor(source_image, cv.COLOR_BGR2GRAY)
        input_grey = cv.cvtColor(input_image, cv.COLOR_BGR2GRAY)
        result = cv.matchTemplate(input_grey, source_grey, self.method)
        min_val, max_val, min_loc, max_loc = cv.minMaxLoc(result)
        if self.method in [cv.TM_SQDIFF, cv.TM_SQDIFF_NORMED]:
            top_left = min_loc
            confidence = 1.0 - min_val
        else:
            top_left = max_loc
            confidence = max_val
        h, w = source_grey.shape[:2]
        bottom_right = (top_left[0]+w, top_left[1] + h)
        x_min = max(top_left[0]- self.margine, 0)
        y_min = max(top_left[1]- self.margine, 0)
        x_max = max(bottom_right[0] + self.margine, input_image.shape[1])
        y_max = max(bottom_right[1] + self.margine, input_image.shape[0])
        cropped_image = input_image[y_min:y_max, x_min:x_max]
        return cropped_image
