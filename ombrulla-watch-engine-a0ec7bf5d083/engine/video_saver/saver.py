import os
import cv2
import time
import datetime


class Video_Saver:
    
    def __init__(self, output_dir:str, chunk_duration_minutes:int=1, frame_rate:int=20):
        self.output_dir = output_dir  # Directory to save the recorded videos
        self.chunk_duration = chunk_duration_minutes * 60  # Convert minutes to seconds
        self.frame_rate = frame_rate  # Frames per second
        self.is_recording = False
        self.out = None
        self.start_time = None  # Timestamp for the start of the current chunk
        self.frame_count = 0  # Count of frames within the current chunk
        self.frame_size = None  # To store the frame size

    def start_recording(self):
        if not self.is_recording:
            current_date = datetime.datetime.now().strftime("%Y%m%d")
            current_time = datetime.datetime.now().strftime("%H%M%S")
            output_folder = os.path.join(self.output_dir, current_date)
            os.makedirs(output_folder, exist_ok=True)
            output_filename = os.path.join(output_folder, f"{current_date}_{current_time}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # Codec for MP4 format
            self.out = cv2.VideoWriter(output_filename, fourcc, self.frame_rate, self.frame_size)
            self.is_recording = True
            self.start_time = time.time()
            self.frame_count = 0
            print(f"Recording started: {output_filename}")
            
    def stop_recording(self):
        if self.is_recording:
            self.is_recording = False
            self.out.release()
            print(f"Video recording stopped. Recorded {self.frame_count} frames.")

    def process_frame(self, frame):
        if not self.is_recording:
            # Set the frame size based on the first frame received
            self.frame_size = (frame.shape[1], frame.shape[0])
            self.start_recording()
        # Write the frame to the video file
        self.out.write(frame)
        self.frame_count += 1
        # Check if the chunk duration has been reached
        elapsed_time = time.time() - self.start_time
        if elapsed_time >= self.chunk_duration:
            self.stop_recording()
            self.start_recording()  # Start a new video chunk