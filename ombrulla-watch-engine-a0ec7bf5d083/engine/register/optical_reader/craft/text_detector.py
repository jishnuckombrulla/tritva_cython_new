# Importing the Pacakges:
from engine.logger import WatchLogger
from .craft import CRAFT
from engine.config import TEXT_DETECTION
from .craft_utils import getDetBoxes, adjustResultCoordinates
from .imgproc import loadImage, resize_aspect_ratio, normalizeMeanVariance


# Importing the Packages
import os
import time 
import torch
import logging

import cv2 as cv
import numpy as np
from typing import Tuple, List
from collections import OrderedDict



class TextDetector:
    
    _instance = None  # Class-level instance for singleton

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(TextDetector, cls).__new__(cls)
        return cls._instance
    
    def __init__(self, model_path:str):
        if not hasattr(self, 'initialized'):
            self.model_path = model_path
            self.cach_path = self.model_path.replace('.pth', '_cached.pth')
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.logger = WatchLogger.get_logger()
            try:
                self.net = self.load_model()
                self.logger.info(f"CRAFT-Running on: {self.device}")
            except Exception as e:
                self.logger.error(f"Error during model initialization: {str(e)}")
            self.initialized = True  # Mark as initialized
       
    # Main Function to Load a model:
    @torch.no_grad()
    def load_model(self) -> CRAFT:
        try:
            loading_time = time.time()
            if os.path.exists(self.cach_path):
                net = CRAFT().to(self.device)
                state_dict = torch.load(self.cach_path, map_location=self.device, weights_only=True)
                state_dict = self._remove_module_prefix(state_dict, logger=self.logger)  # Remove 'module.' prefix
                net.load_state_dict(state_dict)
                self.logger.info(f"Loading cached model from {self.cach_path} ")
                self.logger.info(f"Model loaded in {time.time() - loading_time:.2f} seconds")
                return net
            # If the cached model is missing, load the model and save it
            net = CRAFT().to(self.device)
            state_dict = torch.load(self.model_path, map_location=self.device, weights_only=True)
            state_dict = self._remove_module_prefix(state_dict, logger=self.logger)  # Remove 'module.' prefix
            net.load_state_dict(state_dict)
            net.eval()
            # Cache the model for future use
            torch.save(net.state_dict(), self.cach_path)
            self.logger.info(f"Model state_dict saved to cache at {self.cach_path} ")
            self.logger.info(f"Model loaded in {time.time() - loading_time:.2f} seconds")
            return net
        except Exception as e:
            self.logger.error(f"Error during model loading: {str(e)}")
            raise

    @staticmethod
    def _remove_module_prefix(state_dict: OrderedDict, logger:logging) -> OrderedDict:
        try:
            return OrderedDict((k.replace('module.', ''), v) for k, v in state_dict.items())
        except Exception as e:
            logger.error(f"Error removing module prefix: {str(e)}")
            raise
    
    # Function to do the preprocessing:
    def process_image(self, image: np.ndarray) -> Tuple[torch.Tensor, float, float]:
        try:
            image = loadImage(image)
            img_resized, target_ratio, _ = resize_aspect_ratio(image, 700, interpolation=cv.INTER_LINEAR, mag_ratio=10)
            ratio = 1 / target_ratio
            x = normalizeMeanVariance(img_resized)
            x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(self.device)
            return x, ratio, ratio
        except Exception as e:
            self.logger.error(f"Error processing image: {str(e)}")
            raise

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        try:
            x, self.ratio_h, self.ratio_w = self.process_image(image)
            y, _ = self.net(x)
            return y[0, :, :, 0].cpu().numpy(), y[0, :, :, 1].cpu().numpy()
        except Exception as e:
            self.logger.error(f"Error during prediction: {str(e)}")
            raise
    
    # Function draw the bounding box:
    def get_bounding_boxes(self, score_text: np.ndarray, score_link: np.ndarray) -> List[List[int]]:
        try:
            boxes, _ = getDetBoxes(score_text, score_link, text_threshold=0.3, link_threshold=0.3, low_text=0.1, poly=True)
            return adjustResultCoordinates(boxes, self.ratio_w, self.ratio_h)
        except Exception as e:
            self.logger.error(f"Error getting bounding boxes: {str(e)}")
            raise
    
    # Function draw box:
    @staticmethod
    def draw_bounding_boxes(img: np.ndarray, boxes: List[List[int]], logger:logging) -> np.ndarray:
        try:
            for box in boxes:
                poly = np.array(box).astype(np.int32).reshape((-1, 1, 2))
                cv.polylines(img, [poly], True, color=(0, 0, 255), thickness=2)
            return img
        except Exception as e:
            logger.error(f"Error drawing bounding boxes: {str(e)}")
            raise
    
    
    # Function to do the Text-Detection:
    def detect_text(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        try:
            score_text, score_link = self.predict(img)
            boxes = self.get_bounding_boxes(score_text, score_link)  # Shape: (n, 4, 2)
            if img.shape[0] < 500 or img.shape[1] < 500:
                full_image_box = np.array([
                    [[0, 0]],                           # top-left
                    [[img.shape[1], 0]],               # top-right
                    [[img.shape[1], img.shape[0]]],    # bottom-right
                    [[0, img.shape[0]]]                # bottom-left
                ], dtype=np.float32).reshape(1, 4, 2)
                boxes = full_image_box
            out_img = self.draw_bounding_boxes(img, boxes, logger=self.logger)
            return out_img, boxes
        except Exception as e:
            self.logger.error(f"Error in Text Detector Module: {str(e)}")
            raise