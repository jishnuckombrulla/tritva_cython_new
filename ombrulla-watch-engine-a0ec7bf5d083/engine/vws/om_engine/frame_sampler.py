import time 

# Function to Do the Sampling:
from queue import Queue


class StreamController:
    stoped = True
    def start(self):
        self.stoped = False
        self.q  = Queue(maxsize=25)
        while True:
            if self.stoped:
                break
            frame, c_type = self.q.get()
            self.process(frame, c_type)

    def stop(self):
        self.stoped = True

    def process(self, frame):
        pass

    def run(self, frame, c_type):
        pass


class Sampler(StreamController):  

    def __init__(self, callback_function) -> None:
        self.fps = 30
        self.frame_id = 1
        self.speed = 2
        self.display_ratio = 1
        self.last_frame_time = time.time()
        self.callback_function = callback_function
        self.frame_c = (self.fps/self.speed)*self.display_ratio


    # Function to do the preprocessing:
    def frame_controlls(self, frame, frame_id):
        if frame_id % round(self.frame_c) == 0:
            return frame
        else:
            return None 


    # Function to do the preprocessing:
    def run(self, frame, c_type):
        self.frame_id +=1
        np_frames = self.frame_controlls(frame, self.frame_id)
        if np_frames is not None:
            self.q.put((np_frames, c_type))


    # Function to do the Process:
    def process(self, frame, c_type):
        self.callback_function(frame, c_type)

    
