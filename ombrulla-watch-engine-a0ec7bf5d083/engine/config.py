from collections import namedtuple


MODEL_PATH = '/models/yolov8l.pt'

TEXT_DETECTION = 'models/craft_mlt_25k_cached_cached.pth'

TESSARACT_PATH = 'C:/Program Files/Tesseract-OCR/tesseract.exe'


# Super Glue and Point:
SUPER_POINT =  'models/superpoint_v1.pth'
SUPER_GLUE = 'models/superglue_outdoor.pth'
RESNET_WEIGHT = 'models/resnet50_FPN_Weights.pth'


LOGGER_PATH = 'logger/'

CLASSIFIER = "models/decal_classifier_1.pth"

YOLO_CLASSIFIER = "models/yolo_weight_v2.pt"

MODEL_STATUS_TOPIC = "model/status"

# Paddle OCR model:
PADDLE_DET = "models/en_PP-OCRv3_det_infer"
PADDLE_REC = "models/en_PP-OCRv3_rec_infer"
PADDLE_CLS = "models/ch_ppocr_mobile_v2.0_cls_infer"



OUT_PATH = 'internal_storage/'

DEVICE_ID = 'P4000'

KEYS = {"deviceid", "watch_id", "action", "request_id", "source_type", "source", "stream", "item_master"}


# Detection Names:
DETECTION = namedtuple('DetectionItem', ['frame_id', 'class_list', 'box_list', 'conf_list', 'track_ids', 'model_name'])


# Defining the Prediction-Out.
PREDICTION = namedtuple('PredictionItem', ['frame_id', 
                                               'label', 
                                               'x', 
                                               'y', 
                                               'w', 
                                               'h', 
                                               'score', 
                                               'track_id', 
                                               'track_sum',
                                               'counter_id',
                                               'area',
                                               'location',
                                               'date', 
                                               'time',
                                               'timestamp'])


# Channels:
STATUS_TOPIC = 'watch/status'
RESULT_TOPIC = 'watch/result'
STREAM_TOPIC = 'watch/stream'
HEALTH_TOPIC = 'watch/health'
VISION_CAPTURE = 'vision/capture'


# Broker:  

# MQTT_BROKER = "192.168.29.158"  # Anandhu.
MQTT_BROKER = "192.168.1.30"    # Ambarish wifi.
# MQTT_BROKER = "192.168.133.2"   # Ambarish Hotspot.
# MQTT_BROKER = "192.168.1.2"    # Local

MQTT_PORT = 8883
DB = 'jaipur'


# Example usage
CONFIG = {
    'weights': {
        'Rotation': 1,
        'Structural_similarity': 2,
        'Text': 1
    }
}


# Function to produce Log:
RESULT_LOG_PATH = "loggers/result_log.json"
RESULT_IMAGE = "loggers/out"