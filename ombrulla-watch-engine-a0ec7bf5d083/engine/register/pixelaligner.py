# Importing the necessary modules
from detectors.parent import Detector
from engine.logger import WatchLogger
from .image_register.keyalligner import Align
from .image_register.register import ImageRegister
from .compare_roi.compare_roi import CompareRegion
# from engine.register.optical_reader.optical_reader import CharacterReader
from .optical_reader.character_reader_v2 import CharacterReader_v2



# Importing the Packages:
import os 
import time
import numpy as np

class ImageRegistorDetection(Detector):

    def __init__(self, sources: str, threshold: float = None, reader = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.register_logger = WatchLogger.get_logger()
        self.aligner = Align()
        self.sources = sources
        self.threshold = threshold
        self.reader = reader if reader is not None else CharacterReader_v2()
        self.image_register = None
        self.compare_region = None
        self._last_sources = None  
        self._lazy_init()  

    
    # Lazily initializes ImageRegister if sources have changed. Initializes CompareRegion only once.
    def _lazy_init(self):
        try:
            start_time = time.time()
            # Initialize CompareRegion once
            if self.compare_region is None:
                self._initialize_compare_region()
            # Check if sources have changed for ImageRegister
            if self.sources != self._last_sources:
                self.register_logger.info(f"Sources have changed. Reinitializing ImageRegister for sources: {self.sources}, Time taken {round(time.time()-start_time, 2)}")
                self._initialize_image_register()
                self._last_sources = self.sources
            else:
                self.register_logger.info("No changes in sources. Skipping reinitialization of ImageRegister.")
        except Exception as e:
            self.register_logger.error(f"Error during lazy initialization: {e}")
            raise  # Propagate the exception to handle it upstream if necessary
    
    
    # Initializes or reinitializes the ImageRegister component.
    def _initialize_image_register(self):
        try:
            self.image_register = ImageRegister(self.aligner, self.sources)
        except Exception as e:
            self.register_logger.error(f"Error initializing ImageRegister: {e}")
            raise
    
    
    # Initializes the CompareRegion component. Only called once.
    def _initialize_compare_region(self):
        try:
            self.compare_region = CompareRegion(self.sources, threshold=self.threshold, reader=self.reader)
        except Exception as e:
            self.register_logger.error(f"Error initializing CompareRegion: {e}")
            raise
        
        
    # Placeholder for a detection method that could be implemented in the future. 
    def detect(self, fr_id: int, frame: np.array):
        pass
    
    # Main method to align and compare the image with source data.
    def detect_register(self, image:np.ndarray, frame_name:str):
        try:
            start_alignment_time = time.time()
            fit_cropped, source_data, other_source, error_message = self.image_register.get_alligned(image, frame_name)
            alignment_duration = time.time() - start_alignment_time
            self.register_logger.info(f"Time taken for alignment: %s seconds on process id {os.getpid()}", round(alignment_duration, 2))
            if error_message:
                self.register_logger.error(f"Alignment error: {error_message}")
                return error_message, None
            if fit_cropped is None or source_data is None:
                self.register_logger.error("Alignment failed: No valid cropped image or source data.")
                return "Error: Unable to get aligned image or source data.", None
            # Time the comparison process
            start_comparison_time = time.time()
            result, image_out = self.compare_region.compare_roi(source_data, other_source, fit_cropped, frame_name)
            comparison_duration = time.time() - start_comparison_time
            self.register_logger.info(f"Time taken for comparison: %s seconds on process id {os.getpid()}", round(comparison_duration, 2))
            return result, image_out
        except Exception as e:
            self.register_logger.error(f"Error during detection: {e}")
            return None, None
            
