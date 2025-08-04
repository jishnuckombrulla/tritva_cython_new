from abc import ABC, abstractmethod

class FrameYielder(ABC):
    
    def __init__(self):
        self.stop_signal = False  # Initialize stop signal

    def stop_yielding(self):
        """Sets the stop signal to True."""
        self.stop_signal = True

    @abstractmethod
    def yield_frames(self):
        """Yields frames from the video source."""
        pass
