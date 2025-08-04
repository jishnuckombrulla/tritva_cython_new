# Imported the Packages:
import cv2 as cv
import threading
import torch 
from .loaders import CamLoader,CamLoader2
from .frame_sampler import StreamController
from vws.utils.config import get_models

CATCH_MODEL = get_models('CATCH_MODEL')

class Streaming:

    def __init__(self,  controler:StreamController,  write_path:str=None,   use_vidgear=None) -> None:
        self.cam = None
        self.write_path = write_path
        self.use_vidgear = use_vidgear
        self.running = False
        self.controler = controler 
        self._thread = None


    def set_path(self, write_path:str) -> None:
        if self.running:
            raise "Stream in use"
        self.write_path = write_path



    def connect(self, source, force=False) -> None:
        # print(source)
        threading.Thread(target=self.controler.start, name="Frame Controller").start()
        source = 0 if source == 'webcam' else source
        if self.cam:
            if force:
                self.cam.terminate()
                self.cam = None
        if not self.cam:
            if self.use_vidgear:
                self.cam = CamLoader2(source, write_path=self.write_path)
            else:
                self.cam = CamLoader(source, write_path=self.write_path)
            self.cam.start_recording()



    # The Streamer Object:
    def stream(self):
        self.running = True
        if self.cam:
            for frame in self.cam:
                # Run frame processing in a separate thread
                self.controler.run(frame.data, c_type=CATCH_MODEL)
                yield (b'--frame\r\n'
                        b'Content-Type: image/jpeg\r\n\r\n' + 
                        self.cam.tobytes(frame.data) + 
                        b'\r\n\r\n')

    


    def go_back(self,time: int):
        if self.cam:
            self.cam.go_back(time)



    def go_live(self):
        if self.cam:
            self.cam.go_live()



    def terminate(self):
        self.controler.stop()
        self.running = False
        if self.cam:
            self.cam.terminate()
            if self.cam.cap:
                self.cam.stop()
        else:
            cv.destroyAllWindows()