from vws.mongo import MonogModel
import os
from pymongo import MongoClient
MG_DB_NAME = os.getenv('MG_DB_NAME')
MONGO_DB_CONNECTION = os.getenv('MONGO_DB_CONNECTION')

_client= MongoClient(MONGO_DB_CONNECTION)
_db=MonogModel(_client,MG_DB_NAME)

def get_bool(key,workspace, df_value=None):

    if df_value:
        return df_value

    config = _db.get_documents("config", {"workspace": workspace})
    if config:
        if key == 'DSP':
            if  "YOLO" in config[0]['model_types']:
                return True
           
    return False

def get_labels(key):

    if key == 'ALLOWED_EXTENSIONS':
        return ['jpg','jpeg', 'png', 'HEIC']

    if key == 'LABEL_COLORS':
        return ['red','green','blue','orange','amber','purple','pink','yellow','cyan','teal']

    if key == 'DEFAULT_PARAMETERS':
        return {
                    "epochs": 10,
                    "patience": 50,
                    "batch": 16,
                    "imgsz": 640,
                    "save": True,
                    "save_period": -1,
                    "cache": False,
                    "workers": 8,
                    "name": None,
                    "exist_ok": False,
                    "weights": True,
                    "optimizer": 'auto',
                    "verbose": False,
                    "seed": 0,
                    "deterministic": True,
                    "single_cls": False,
                    "rect": False,
                    "cos_lr": False,
                    "close_mosaic": 10,
                    "resume": False,
                    "amp": True,
                    "fraction": 1.0,
                    "profile": False,
                    "freeze": None,
                    "lr0": 0.01,
                    "lrf": 0.01,
                    "momentum": 0.937,
                    "weight_decay": 0.0005,
                    "warmup_epochs": 3.0,
                    "warmup_momentum": 0.8,
                    "warmup_bias_lr": 0.1,
                    "box": 7.5,
                    "cls": 0.5,
                    "dfl": 1.5,
                    "pose": 12.0,
                    "kobj": 2.0,
                    "label_smoothing": 0.0,
                    "nbs": 64,
                    "overlap_mask": True,
                    "mask_ratio": 4,
                    "dropout": 0.0,
                    "val": True }



    if key == 'UNKNOWN_LABEL':
        return  "Unknown"


def get_models(key):

    if key == 'CATCH_MODEL':
        return  "catch"
    
    if key == 'IGNORE_MODEL':
        return  "ignore"

def get_space_project(username):
    ws=""
    pjt=""
 
    if username:
        data=_db.get_documents("users",{"username":username})
    if data:
        if "active_space"in data[0]:
            ws= data[0]['active_space']

        if "current_project"in data[0]:
            pjt= data[0]['current_project']

    return ws,pjt


