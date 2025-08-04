# Importing the packages:
import numpy as np



# Defining the Parent Class:
class Detector:
    
    def __init__(self, model_path=None, tracker=None, conf=None, iou=None, reader=None) -> None:
        self.model_path = model_path
        self.tracker = tracker
        self.conf = conf if conf else 0.1
        self.iou = iou if iou else 0.5
        self.reader = reader
    

    def detect(self, fr_id:int,  frame:np.array):
         raise NotImplementedError("Subclasses must implement get_count method.")