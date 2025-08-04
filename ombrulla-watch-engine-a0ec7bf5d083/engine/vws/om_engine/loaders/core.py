from pathlib import Path
import numpy as np
import cv2 as cv

IMG_FORMATS = 'bmp', 'dng', 'jpeg', 'jpg', 'mpo', 'png', 'tif', 'tiff', 'webp', 'pfm'

# include video suffixes
VID_FORMATS = 'asf', 'avi', 'gif', 'm4v', 'mkv', 'mov', 'mp4', 'mpeg', 'mpg', 'ts', 'wmv'

class LoaderOptions(object):
    """
    Load options
    """

class Loader(object):
    """
    Loader input data
    """

    def __iter__(self):
        return self

    def __next__(self):
        raise StopIteration
    
    def terminate(self):
        raise StopIteration

    def is_file(self, source: str):
        return Path(source).suffix[1:] in (IMG_FORMATS + VID_FORMATS)
    
    def is_image(self, source: str):
        return Path(source).suffix[1:] in IMG_FORMATS

    def read_data(self):
        return None

    def get_data(self):
        """
        Get data from source
        """
        return self.read_data()

    def tobytes(self, data):
        ret, img = cv.imencode('.jpg', data)
        return img.tobytes()

class FrameData:
    def __init__(self, is_video: bool, source: str, data:np.ndarray, source_index: int, vid_stride:int, frame_index=None, total_frame=None) -> None:
        self.is_video = is_video
        self.source = source
        self.data = data
        self.source_index = source_index
        self.vid_stride = vid_stride
        self.frame_index = frame_index
        self.total_frame = total_frame