# Logger Models:
from engine.logger import WatchLogger

# CRAFT Modules:
from .craft import CRAFT
from .craft_utils import getDetBoxes, adjustResultCoordinates
from .imgproc import loadImage, resize_aspect_ratio, normalizeMeanVariance

# Importing the Packages:
import os
import torch
import cv2 as cv
import numpy as np
import logging
import torch.multiprocessing as mp
from collections import OrderedDict
from typing import Tuple, List

# Setting the spawn context for torch.multiprocessing
mp_ctx = mp.get_context("spawn")


# A process-aware shared model manager that ensures a single GPU model instance across different processes
class SharedGPU:
    _instance = None
    _process_id = None
    _lock = mp.Lock()
    _model_ready = mp_ctx.Event()
    _shared_dict = None
    _logger = WatchLogger.get_logger()  # Configure logger here

    @classmethod
    def initialize_shared_memory(cls, model_path: str):
        cls._logger.info("Initializing shared memory and loading model state.")
        cls._shared_dict = mp_ctx.Manager().dict()
        device = torch.device("cuda")
        cls._logger.info("Setting up model on CUDA device.")
        model = CRAFT().to(device)
        cls._logger.info(f"Loading model state from path: {model_path}")
        try:
            state_dict = torch.load(model_path, map_location=device, weights_only=True)
            state_dict = OrderedDict((k.replace("module.", ""), v) for k, v in state_dict.items())
            cls._shared_dict['model_state'] = state_dict
            cls._logger.info("Model state successfully loaded and stored in shared memory.")
        except Exception as e:
            cls._logger.error(f"Failed to load model state from {model_path}: {e}")
            raise e
        cls._model_ready.set()  # Signal that the model is ready
        cls._logger.info("Model ready signal set for all processes.")

    @classmethod
    def get_instance(cls) -> 'SharedGPU':
        current_pid = os.getpid()
        cls._logger.debug(f"Requesting ProcessSharedModel instance for PID {current_pid}.")
        if cls._instance is None or cls._process_id != current_pid:
            with cls._lock:
                if cls._instance is None or cls._process_id != current_pid:
                    cls._logger.info(f"Creating new ProcessSharedModel instance for PID {current_pid}.")
                    cls._instance = super(SharedGPU, cls).__new__(cls)
                    cls._process_id = current_pid
                    cls._instance._initialize()
                    cls._logger.info(f"ProcessSharedModel instance created for PID {current_pid}.")
        return cls._instance

    def _initialize(self):
        self._logger.info(f"Process {os.getpid()} entering _initialize.")
        self._model_ready.wait()  # Wait for the model to be loaded and ready
        self._logger.info(f"Process {os.getpid()} passed _model_ready.wait().")
        self.device = torch.device("cuda")
        self.logger = WatchLogger.get_logger()
        self.logger.info("Initializing model for current process.")
        self.net = CRAFT().to(self.device)
        self.logger.info("Loading model state from shared memory.")
        self.net.load_state_dict(self._shared_dict['model_state'])
        self.net.eval()
        self.logger.info(f"Model initialized and set to eval mode in process {os.getpid()}.")

class TextDetector:
    
    def __init__(self):
        self.logger = WatchLogger.get_logger()
        self.logger.info("Initializing ProcessAwareTextDetector instance.")
        self.shared_model = SharedGPU.get_instance()
        self.logger.info(f"Obtained ProcessSharedModel instance of type: {type(self.shared_model)}")
        self.device = self.shared_model.device
        self.net = self.shared_model.net

    @staticmethod
    def initialize_for_multiprocessing(model_path: str):
        WatchLogger.get_logger().info(f"Initializing shared memory for multiprocessing with model path: {model_path}")
        SharedGPU.initialize_shared_memory(model_path)

    def process_image(self, image: np.ndarray) -> Tuple[torch.Tensor, float, float]:
        try:
            self.logger.info("Starting image processing for text detection.")
            image = loadImage(image)
            img_resized, target_ratio, _ = resize_aspect_ratio(
                image, 700, interpolation=cv.INTER_LINEAR, mag_ratio=10
            )
            self.logger.debug(f"Image resized with target ratio: {target_ratio}")
            ratio = 1 / target_ratio
            x = normalizeMeanVariance(img_resized)
            x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(self.device)
            self.logger.info("Image pre-processing completed.")
            return x, ratio, ratio
        except Exception as e:
            self.logger.error(f"Error processing image: {str(e)}")
            raise

    @staticmethod
    def draw_bounding_boxes(img: np.ndarray, boxes: List[List[int]], logger: logging) -> np.ndarray:
        try:
            logger.info("Drawing bounding boxes on the image.")
            for box in boxes:
                poly = np.array(box).astype(np.int32).reshape((-1, 1, 2))
                cv.polylines(img, [poly], True, color=(0, 0, 255), thickness=2)
            logger.info("Bounding boxes drawn successfully.")
            return img
        except Exception as e:
            logger.error(f"Error drawing bounding boxes: {str(e)}")
            raise

    @torch.no_grad()
    def detect_text(self, img: np.ndarray) -> Tuple[np.ndarray, List[List[int]]]:
        try:
            self.logger.info("Starting text detection process.")
            x, ratio_h, ratio_w = self.process_image(img)
            self.logger.info("Image processed successfully for model inference.")
            y, _ = self.net(x)
            self.logger.debug("Model inference completed.")
            score_text = y[0, :, :, 0].cpu().numpy()
            score_link = y[0, :, :, 1].cpu().numpy()
            self.logger.debug("Score maps extracted from model output.")
            boxes, _ = getDetBoxes(
                score_text, score_link, 
                text_threshold=0.3, 
                link_threshold=0.3, 
                low_text=0.1, 
                poly=True
            )
            boxes = adjustResultCoordinates(boxes, ratio_w, ratio_h)
            self.logger.info(f"Detected {len(boxes)} text boxes after coordinate adjustment.")
            out_img = self.draw_bounding_boxes(img.copy(), boxes, self.logger)
            self.logger.info("Bounding boxes drawn on image successfully.")
            return out_img, boxes
        except Exception as e:
            self.logger.error(f"Error in text detection: {str(e)}")
            raise

