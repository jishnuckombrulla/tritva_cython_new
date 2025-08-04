# Importing the Packages:
import cv2
import time 
import torch
import base64
import numpy as np
from PIL import Image
from ultralytics import YOLO
from collections import namedtuple

# Importing the Parent Class
from  engine.config import MODEL_PATH
from .parent import Detector


# Detection Names:
DetectionItem = namedtuple('DetectionItem', ['frame_id', 'class_list', 'box_list', 'conf_list', 'track_ids', 'model_name'])



# Image Detector Class:
class ImageDetector(Detector):

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.model_paths = [MODEL_PATH]
        self.initialize_models()

    # Function to Initialize the Models:
    def initialize_models(self):
        # Checking if Cuda is Available:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.detector_models = []
        self.model_names = []
        try:
            for model_path in self.model_paths:
                model = YOLO(model_path).to(self.device)
                self.detector_models.append(model)
                self.model_names.append(model.names)
            print(f"Models Loaded to {self.device} in Yolo Detector")
        except Exception as e:
            raise e



    # Function to split the dictionary:
    def split_single_detection_dict(self, original_dict: dict):
        # Retrieve values with default empty lists
        class_list = original_dict.get('class_list', [])
        box_list = original_dict.get('box_list', {})
        conf_list = original_dict.get('conf_list', [])
        track_ids = original_dict.get('track_ids', [])
        # Determine the length of the lists
        list_length = max(map(len, [class_list, box_list, conf_list, track_ids]))
        # Create named tuples for each item in the dictionary
        detection_items = [DetectionItem(
            model_name = original_dict.get('model_name', None),
            frame_id=original_dict.get('frame_id', None),
            class_list=[class_list[i]] if i < len(class_list) else [],
            box_list=box_list.get(f'box_{i}', {}),
            conf_list=[conf_list[i]]if i < len(conf_list) else [],
            track_ids=[track_ids[i]] if i < len(track_ids) else [],
        ) for i in range(list_length)]
        return detection_items


    # Function to make the frames compatable with YOLO-V8 Model:
    def resize_and_preprocess_for_yolo(self, frame, stride=32):
        try:
            height, width = frame.shape[:2]
            new_height = (height // stride) * stride
            new_width = (width // stride) * stride
            resized_frame = np.array(Image.fromarray(frame).resize((new_width, new_height)))
            tensor_frame = torch.from_numpy(resized_frame).permute(2, 0, 1).unsqueeze(0).to(self.device, non_blocking=True)
            tensor_frame = tensor_frame.float() / 255.0
            return tensor_frame, resized_frame
        except Exception as e:
            print(f"Error processing frame: {e}")


    def resize_and_preprocess_for_yolo_v1(self, frame, stride=32):
        try:
            start_time = time.time()  # Capture the start time
            # Use OpenCV to resize the frame efficiently
            height, width = frame.shape[:2]
            new_height = (height // stride) * stride
            new_width = (width // stride) * stride
            # Resize the frame using OpenCV
            resized_frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
            # Convert the resized frame to a tensor
            tensor_frame = torch.from_numpy(resized_frame).permute(2, 0, 1).unsqueeze(0).to(self.device, non_blocking=True)
            # Normalize the tensor
            tensor_frame = tensor_frame.float().div_(255.0)
            end_time = time.time()  # Capture the end time
            elapsed_time = end_time - start_time  # Calculate elapsed time
            print("Time Taken for converting == ", round(elapsed_time, 2))
            return tensor_frame, resized_frame
        except Exception as e:
            print(f"Error processing frame: {e}")
            return None, None



    # Function to do the detections:
    def detect(self, fr_id: int, frame: np.array):
        detection_result = []
        start_time = time.time()  # Capture the start time
        try:
            for model, model_names in zip(self.detector_models, self.model_names):
                frame, _ = self.resize_and_preprocess_for_yolo_v1(frame)
                results = model.predict(frame, verbose=False, conf=0.20, iou=0.30)
                # results = model.track(frame, verbose=False, conf=self.conf, iou=self.iou, tracker="bytetrack.yaml")
                if results is not None:
                    for idx, res in enumerate(results):
                        box_list = res.boxes.xywh.cpu().numpy().tolist() if res.boxes.xywh is not None else []
                        cls_list = [model_names.get(i, '') for i in res.boxes.cls.cpu().numpy().tolist()] if res.boxes.cls is not None else []
                        conf_list = [round(conf * 100) for conf in res.boxes.conf.cpu().numpy().tolist()] if res.boxes.conf is not None else []
                        track_ids = res.boxes.id.int().cpu().tolist() if res.boxes.id is not None else []
                        box_dict = {f'box_{i}': {'x': box[0], 'y': box[1], 'w': box[2], 'h': box[3]} for i, box in enumerate(box_list)}
                        defect_dict = {
                            'frame_id': fr_id,  # Assuming 'idx' is the frame number
                            'class_list': cls_list,
                            'box_list': box_dict,
                            'conf_list': conf_list,
                            'track_ids': track_ids,
                            'model_name': "MODEL-1"
                        }
                        # print("Data Daat",self.split_single_detection_dict(defect_dict))
                        detection_result.extend(self.split_single_detection_dict(defect_dict))
                        
        except Exception as e:
            raise e
        end_time = time.time()  # Capture the end time
        elapsed_time = end_time - start_time  # Calculate elapsed time
        print("Time Taken == ", round(elapsed_time, 2))
        print(detection_result)
        self.draw_bounding_boxes(frame, detection_result)
        return detection_result
    
    # Function to draw_bounding box:
    def draw_bounding_boxes(self, img, prediction_items):
        # Ensure the input image is a NumPy array
        if isinstance(img, torch.Tensor):
            img = self.tensor_to_original_numpy(img)
        for item in prediction_items:
            # Calculate bounding box coordinates
            x, y, w, h = int(item.box_list['x']), int(item.box_list['y']), int(item.box_list['w']), int(item.box_list['h'])
            x_tl = int(x - w / 2)
            y_tl = int(y - h / 2)
            x_br = int(x + w / 2)
            y_br = int(y + h / 2)
            # Draw the bounding box
            cv2.rectangle(img, (x_tl, y_tl), (x_br, y_br), (0, 255, 0), 2)  # Green bounding box
            # Prepare text for bounding box
            text = f"{item.class_list[0]} ({item.conf_list[0]}%)"
            text_x = x_tl
            text_y = y_tl - 10  # Adjust text position above the bounding box
            # Draw text above the bounding box
            cv2.putText(img, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        # Debug the image size before resizing
        print(f"Original image size: {img.shape}")
        # Check if image dimensions are valid for resizing
        if img.shape[1] > 0 and img.shape[0] > 0:
            # Resize the image for display
            try:
                resized_img = cv2.resize(img, (640, 480))
            except cv2.error as e:
                print(f"Error resizing image: {e}")
                return
        else:
            print("Error: Invalid image dimensions for resizing.")
            return
        # Display the image in a window
        cv2.imshow('Detected Objects', resized_img)
        cv2.waitKey(1)  # Wait for 1 ms to display the image


    # Funtion to convert the image to tesnor:
    def tensor_to_original_numpy(self, tensor):
        try:
            # Ensure the tensor is on the CPU and not normalized
            tensor = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
            # Assuming the original image was normalized by dividing by 255.0
            tensor = (tensor * 255.0).astype(np.uint8)
            # Convert from RGB back to BGR (if necessary)
            tensor = cv2.cvtColor(tensor, cv2.COLOR_RGB2BGR)
            return tensor
        except Exception as e:
            print(f"Error converting tensor to numpy: {e}")
            return None