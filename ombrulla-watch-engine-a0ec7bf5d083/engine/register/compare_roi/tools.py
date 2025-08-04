import cv2 as cv
import numpy as np



class ImageProcessor:
    
    @staticmethod
    def show_image(name, image):
        cv.imshow(name, cv.resize(image, (500, 500)))
        cv.waitKey(0)
        cv.destroyAllWindows()

    @staticmethod
    def sigmoid(x, scale=1):
        if x > 2000:
            return 1.0
        return 1 / (1 + np.exp(-x / scale))

    @staticmethod
    def normalize_foreground_percentage(foreground_percentage):
        return min(1.0, foreground_percentage / 100.0)

    @staticmethod
    def convert_to_grayscale(image:np.ndarray):
        # Check if the image has 3 channels (BGR), then convert to grayscale
        if len(image.shape) == 3 and image.shape[2] == 3:
            return cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        # If it's already a single-channel image, return it as is
        elif len(image.shape) == 2:
            return image
        else:
            raise ValueError("Input image format not supported.")

    @staticmethod
    def apply_fuzz_threshold(diff_image, fuzz_percentage):
        norm_diff = cv.normalize(diff_image, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
        fuzz_value = int(fuzz_percentage * 255 / 100)
        _, thresh_image = cv.threshold(norm_diff, fuzz_value, 255, cv.THRESH_BINARY_INV)
        return thresh_image

    @staticmethod
    def draw_boxes_on_image(image, boxes, color=(0, 255, 0), thickness=2):
        image_with_boxes = image.copy()
        for (x, y, width, height) in boxes:
            top_left = (x, y)
            bottom_right = (x + width, y + height)
            cv.rectangle(image_with_boxes, top_left, bottom_right, color, thickness)
        return image_with_boxes

    @staticmethod
    def overlay_images(background_image, overlay_image, alpha=0):
        if background_image.shape != overlay_image.shape:
            raise ValueError("Both images must be of the same size.")
        return cv.addWeighted(overlay_image, alpha, background_image, 1 - alpha, 0)

