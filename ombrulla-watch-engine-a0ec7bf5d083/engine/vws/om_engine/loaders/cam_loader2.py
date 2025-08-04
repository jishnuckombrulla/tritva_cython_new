from .core import FrameData, Loader
from vidgear.gears import CamGear
import cv2 as cv
import queue
import json
import os

_TERMINATE = 2
_IDLE = 0
_STREAM = 1 

fourcc = cv.VideoWriter_fourcc(*'XVID')

class CamLoader2(Loader):
    """
    Load data from single source file
    """
    def __init__(self, source, vid_stride:int=1,write_path:str=None, video_save_duration:int=1) -> None:
        # self.cap = cv.VideoCapture(source)
        self.frame_index = 0
        self.vid_stride = vid_stride
        self.status = _IDLE
        self.source = source
        self.cap = None
        self.out = None
        self.recording = False
        self.playtime_offset = 0
        self.fps = 20
        self.write_max_frame = video_save_duration * 60 * self.fps
        self.write_frame = 0
        self.write_index = 0
        self.max_sec_in_cache = 30
        self.write_path = write_path
        self.cache_q = queue.Queue(maxsize=self.fps*self.max_sec_in_cache)
        if write_path:
            _mfile = write_path + "/live-stream-meta.json"
            if os.path.exists(_mfile):
                with open(write_path + "/live-stream-meta.json", "r") as json_file:
                    data = json.load(json_file)
                    self.write_index = data['index'] if 'index' in data else 0


    def __iter__(self):
        self.status = _STREAM
        print('Streaming...')
        self.cap = CamGear(source=self.source).start()
        return self
  
    def __next__(self):
        if self.status == _TERMINATE:
            raise StopIteration
        frame = self.cap.read()
        print("Frame_Shape:",frame.shape)
        if frame is None:
            raise StopIteration
        
        self._write(frame)
        if self.playtime_offset > 0:
            try:
                frame = self.cache_q.get(True, timeout=1)
            except queue.Empty:
                raise StopIteration
            
        res = FrameData(
                is_video=True, 
                source=self.source, 
                data=frame, 
                source_index=0, 
                frame_index=self.frame_index, 
                vid_stride=self.vid_stride
                )
        self.frame_index += 1
        return res
    
    def _write(self, frame):
        if self.cache_q.full():
            self.cache_q.get()
        self.cache_q.put(frame)
        if self.recording and self.out:
            if self.write_frame == self.write_max_frame:
                self.out.release()
                self._init_writer()
                self.write_frame = 0
                self.write_index += 1
            else:
                self.write_frame += 1
            self.out.write(frame)
        
    
    def _init_writer(self, ):
        if self.write_path:
            with open(self.write_path + "/live-stream-meta.json", "w") as json_file:
                json.dump({"index": self.write_index+1}, json_file)
            self.out = cv.VideoWriter(self.write_path+'/'+str(self.write_index)+'.avi', fourcc, self.fps, (640, 480))

    def start_recording(self):
        self.recording = True
        if not self.out:
            self._init_writer()


    def stop_recording(self):
        self.recording = False
        if self.out is not None:
            self.out.release()


    def go_back(self,time: int):
        self.playtime_offset += time


    def go_live(self):
        self.playtime_offset = 0


    def terminate(self):
        self.status = _TERMINATE
    
    def stop(self):
        if self.cap:
            self.cap.stop()
        self.stop_recording()

    def __del__(self):
        if self.cap:
            self.cap.stop()
        self.stop_recording()
        cv.destroyAllWindows()
