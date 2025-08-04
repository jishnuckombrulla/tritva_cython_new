from engine.logger import WatchLogger
from .parent_yielder import FrameYielder
import cv2
from multiprocessing.synchronize import Event
from typing import Generator, Optional
import numpy as np

class OpenCVCameraYielder(FrameYielder):
    
    def __init__(self, stop_signal: Event):
        self.cap: Optional[cv2.VideoCapture] = None
        self.stop_signal = stop_signal
        self.logger = WatchLogger.get_logger()

    # Main function to yield frames:
    def yield_frames(self, connection_key: int) -> Generator[np.ndarray, None, None]:
        self.logger.info(f"Initializing camera with connection key: {connection_key}")
        self.cap = cv2.VideoCapture(connection_key)
        if not self.cap.isOpened():
            error_msg = f"Error: Could not open camera {connection_key}"
            self.logger.error(error_msg)
            raise RuntimeError(error_msg)
        try:
            while not self.stop_signal.is_set():  # Using is_set() to check Event state
                ret, frame = self.cap.read()
                if not ret:
                    self.logger.warning(f"Failed to grab frame from camera {connection_key}")
                    break
                self.logger.debug(f"Captured frame with shape: {frame.shape}")
                yield frame
            self.logger.info(f"Camera {connection_key} stopped gracefully")
        except Exception as e:
            self.logger.error(f"Error while capturing frames: {str(e)}")
            raise
        finally:
            self._release_camera()

    # Function to release the Camera:
    def _release_camera(self) -> None:
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
            self.logger.info("Camera released")
            self.cap = None
            
            
    # Function to do deletion of this class instance:
    def __del__(self):
        self._release_camera()