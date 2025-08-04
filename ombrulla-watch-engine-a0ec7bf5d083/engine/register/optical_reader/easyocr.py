import cv2 as cv
import easyocr
import numpy as np



class CharacterEasy:

    def __init__(self):
        self.reader = easyocr.Reader(["en"], gpu=True)
    

    def read_text(self, image:np.ndarray):
        result = self.reader.readtext(image)
        for (bbox, text, confidence) in result:
            print(f"Detected text: {text} with confidence :{confidence}")
            top_left = tuple(map(int,bbox[0]))
            bottom_right = tuple(map(int, bbox[2]))
            cv.rectangle(image, top_left, bottom_right,(0,0,255), 2)
        return image