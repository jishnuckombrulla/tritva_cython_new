from .parent_yielder import FrameYielder
from engine.logger import WatchLogger

import time
import neoapi
import numpy as np
import cv2 as cv
from typing import Generator, Optional
from multiprocessing.synchronize import Event


class NeoApiCameraYielder(FrameYielder):
    """Class for yielding frames from a neoapi camera."""

    def __init__(self, stop_signal: Event):
        super().__init__()
        self.stop_signal = stop_signal
        self.logger = WatchLogger.get_logger()
        self.camera = None
        self.empty_frame_count = 0  # Counter for empty frames

    def _initialize_camera(self, connection_key: Optional[str] = None):
        """Initializes the camera and sets parameters."""
        try:
            start_time = time.time()  # Start timing
            self.camera = neoapi.Cam()
            
            # Connect to the camera
            if connection_key:
                self.camera.Connect(connection_key)
            if not self.camera.IsConnected():
                error_msg = "Error: Failed to connect to the neoapi camera."
                self.logger.error(error_msg)
                raise RuntimeError(error_msg)
            self.logger.info(f"Camera connected in {time.time() - start_time:.2f}s")

            # Configure camera settings
            self.camera.f.ExposureAuto.SetString("Off")  # Disable auto exposure
            self.camera.f.ExposureTime.Set(90000)  # Set exposure time (100 ms)
            try:
                self.camera.f.PixelFormat.SetString('BayerRG8')  # Set pixel format
            except Exception as e:
                self.logger.error(f"Error setting pixel format: {str(e)}")
                self._release_camera()
                raise
            self.camera.f.AcquisitionFrameRateEnable.Set(True)  # Enable frame rate control
            self.camera.f.AcquisitionFrameRate.Set(2)  # Set frame rate to 2 fps
            self.logger.info(f"Camera initialized in {time.time() - start_time:.2f}s")
        except Exception as e:
            self.logger.error(f"Camera initialization failed: {str(e)}")
            self._release_camera()
            raise

    def yield_frames(self, connection_key: Optional[str] = None) -> Generator[np.ndarray, None, None]:
        """Generator function to yield frames from the camera."""
        if not self.camera or not self.camera.IsConnected():
            self._initialize_camera(connection_key)  # Initialize the camera only once
        try:
            self.logger.info("Starting frame capture from neoapi camera.")
            while not self.stop_signal.is_set():
                try:
                    img_obj = self.camera.GetImage()
                    if self.stop_signal.is_set():  # Check the stop signal again after acquisition
                        break
                    if img_obj is not None:
                        frame = img_obj.GetNPArray()
                        if frame is not None and frame.size > 0:
                            # Reset the empty frame counter when a valid frame is received
                            self.empty_frame_count = 0
                            frame = cv.cvtColor(frame, cv.COLOR_BAYER_BG2BGR)
                            yield frame
                        else:
                            self.empty_frame_count += 1
                            if self.empty_frame_count % 50 == 0:  # Log every 50 empty frames
                                self.logger.warning(f"Received {self.empty_frame_count} consecutive empty frames.")
                    else:
                        self.logger.warning("Failed to retrieve image object from camera.")
                except Exception as e:
                    self.logger.error(f"Error retrieving or processing image: {str(e)}")
                    break
        except Exception as e:
            self.logger.error(f"Error during frame capture: {str(e)}")
            raise
        finally:
            self._release_camera()

    def _release_camera(self):
        """Releases the camera and cleans up resources."""
        if self.camera:
            if self.camera.IsConnected():
                self.camera.Disconnect()
                self.logger.info("Camera disconnected.")
            self.camera = None  # Dereference the camera object

    def __del__(self):
        """Destructor to release the camera resources."""
        self._release_camera()
