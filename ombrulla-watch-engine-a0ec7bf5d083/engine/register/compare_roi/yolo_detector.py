import cv2 as cv
import torch
import numpy as np
from ultralytics import YOLO

from engine.config import YOLO_CLASSIFIER
from engine.logger import WatchLogger



class YoloDecalClassifier:

    def __init__(self):
        self.logger = WatchLogger.get_logger()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        try:
            self.model = YOLO(YOLO_CLASSIFIER)
            self.logger.info(f"Yolo model is Loaded to {self.device}")
        except Exception as e:
            self.logger.error("Failed to Load Model")
        
    def preprocess_image(self,image:np.array):
        try:
            if image is None:
                # self.logger.error(f"Image is not loadedf correctly for preprocessing : {e}")
                return np.zeros((224, 224, 3), dtype=np.uint8)
            # Resize to make the image larger
            scale_factor = 2
            resized_image = cv.resize(image, None, fx=scale_factor, fy=scale_factor, interpolation=cv.INTER_CUBIC)
            # Convert to grayscale
            gray_image = cv.cvtColor(resized_image, cv.COLOR_BGR2GRAY)
            # Apply histogram equalization with CLAHE (with reduced clipLimit)
            clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced_image = clahe.apply(gray_image)
            
            # Apply gentler unsharp masking
            gaussian = cv.GaussianBlur(enhanced_image, (0, 0), 1)  # Reduced sigma from 2.0 to 1.5
            unsharp_image = cv.addWeighted(enhanced_image, 1.3, gaussian, -0.3, 0)  # Reduced weights
            
            # Apply milder sharpening kernel
            kernel = np.array([[-0.5,-0.5,-0.5],
                            [-0.5, 5,-0.5],   # Reduced surrounding values from -1 to -0.5
                            [-0.5,-0.5,-0.5]])
            sharpened = cv.filter2D(unsharp_image, -1, kernel)
            # Denoise with gentle parameters
            denoised = cv.fastNlMeansDenoising(sharpened.astype(np.uint8), None, h=5, searchWindowSize=11)
            return denoised
        except Exception as e:
            self.logger.error(f"Error in preprocessing image for yolo inference: {e}")
            return image
        
    def classify(self, img:np.array):
        try:
            results = self.model.predict(img,device = self.device, verbose = False)
            if len(results[0]) == 0:
                return None
            result = results[0]
            predicted_class = result.probs.top1
            predicted_name = result.names[predicted_class]
            return predicted_name
        except Exception as e:
            self.logger.error(f"Error in preprocessing image for yolo inference: {e}")
            return None


    def predict_decal(self,image:np.array):
        image = self.preprocess_image(image)
        return self.classify(image)


