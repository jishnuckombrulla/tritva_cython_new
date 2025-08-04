# Importing the Packages:
import os, sys
import torch 
import datetime
import cv2 as cv
import numpy as np
import pandas as pd
sys.path.append('src')

# Importing the Modules:
# from vision_engine.signal_processing.signal_process import SignalProcess

from vision.src.watch.dsp.signal_process import SignalProcess
from vision.src.watch.detector.yolo_detector import YoloDetector
from vision.src.watch.predictor import Predictor

from vision.src.utility import transform_coordinates
from vws.mongo import MonogModel
from vision.src.vision_engine.utility import get_coordinates, merge_intersection

# Passing the Model PATH:

model_path = os.path.join('src' , 'resources','textiles','models','vision_model_1.pt')


# Creating the Class:
class DSPSaver:

    def __init__(self,  workspace:str, project:str, src_image_path:str, upload_dir:str, model_path:str, output_path:str) -> None:
        self.dsp = SignalProcess(distance_thres=300, area_thresh=1000)
        self.predictor_instance = init_detector(model_path=model_path, tracker="bytetrack.yaml", conf=0.0, iou=0.0, out=output_path)
        self.save_path = None
        self.skip_frames = 10
        self.fps = 20
        self.speed = 2
        self.display_ratio = 1
        self.upload_dir = upload_dir
        self.workspace = workspace
        self.project = project
        self.item_name = "General"
        self.src_image = self.init_kernal(src_image_path)
        


    # Function to Initilise the Kernal_Image:
    def init_kernal(self, src_image_path):
        if src_image_path is None:
            raise ValueError("Source image path is None.")
        if not os.path.exists(src_image_path):
            raise FileNotFoundError(f"Source image '{src_image_path}' does not exist.")
        img = cv.imread(src_image_path)
        return img

    # Function to Save the Path:
    def set_item_name(self, name:str):
        self.item_name = name


    # Function to Save the Path:
    def set_save_path(self, save_path:str):
        self.save_path = save_path


    # Function to Run DSP:
    def run_dsp(self, img:np.array, c_type):
        model_box = self.predictor_instance.predict(0, img)
        model_box = get_coordinates(model_box)
        result, signal_box = self.dsp.process_signals(img, self.src_image)
        merged_box  = merge_intersection(model_box, signal_box)
        if len(merged_box) == 0:
            return
        dict_boxes = transform_coordinates(merged_box, c_type)
        #mongo db connection
        db= MonogModel(self.workspace)
        collection_name=f"{self.project}_source"
        db.create_collection(collection_name)
        documents_list=db.get_documents(collection_name)
        flen = len(documents_list)
        f_data = []
        errors = []
        current_datetime = datetime.datetime.now()
        formatted_date = current_datetime.strftime("%Y-%m-%d")
        formatted_time = current_datetime.strftime("%H:%M:%S")
        filename = str((flen+1))+'.jpg'
        # Save img to os.path.join(upload_dir, filename)
        cv.imwrite(os.path.join(self.upload_dir, filename), img)
        height, width = img.shape[:2]
        flen += 1
        # signal_process_status = True
        if dict_boxes:
            signal_process_status = True
        else:
            signal_process_status = None
        f_data.append({
            "source": 'snapshot',
            "folder": self.item_name,
            "file_type": 'jpg',
            "height":int(height),
            "width":int(width),
            "display_name": filename,
            "file_name": filename,
            "src_path": "snapshot/" + filename,
            "status": "draft",
            "upload_date": formatted_date,
            "upload_time": formatted_time,
            "annotations": dict_boxes,
            "signal_process_status": signal_process_status
        })
        if f_data:
            #new_df = pd.DataFrame(f_data)
            #df = pd.concat([df, new_df], ignore_index=True)
            #df.to_csv(self.source_file, index=False)
            db.create_document(collection_name,f_data)
       
    



# Creating a Global Function.
def init_detector(model_path, tracker, conf, iou, out):
    yolo = YoloDetector(model_path=model_path, tracker=tracker, conf=conf, iou=iou)
    predictor_instance = Predictor(yolo, out, pixel_ration=0.1)
    return predictor_instance

