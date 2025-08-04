# Importing the modules:
from engine.logger import WatchLogger


# Importing the Modules:
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from collections import defaultdict
from typing import Dict, List, Any


class DecalInspectionMetrics:
    
    def __init__(self):
        self.system_results = defaultdict(lambda: defaultdict(list))
        self.user_results = defaultdict(lambda: defaultdict(list))
        self.logger = WatchLogger.get_logger()

    # Add system feedback for items and slices."""
    def add_system_feedback(self, system_output: Dict[str, Any]):
        try:
            for decal_result in system_output["result"]:
                decal_name = decal_result["decal_name"]
                system_detection = decal_result["result"]["detection_result"]
                self.system_results[system_output["item_name"]][system_output["slice_name"]].append(
                    {"decal_name": decal_name, "detection_result": system_detection}
                )
            self.logger.info(f"System feedback added for item: {system_output['item_name']}, slice: {system_output['slice_name']}")
        except Exception as e:
            self.logger.error(f"Error adding system feedback: {e}")


    # Add user feedback for items and slices."""
    def add_user_feedback(self, user_output: Dict[str, Any]):
        try:
            for decal_result in user_output["result"]:
                decal_name = decal_result["decal_name"]
                user_detection = decal_result["detection_result"]
                self.user_results[user_output["item_name"]][user_output["slice_name"]].append(
                    {"decal_name": decal_name, "detection_result": user_detection}
                )
            self.logger.info(f"User feedback added for item: {user_output['item_name']}, slice: {user_output['slice_name']}")
        except Exception as e:
            self.logger.error(f"Error adding user feedback: {e}")



    # Compute the metrics at the item, slice, and decal level. 
    def compute_metrics(self):
        item_metrics = {}
        try:
            for item_name, slices in self.system_results.items():
                if item_name not in self.user_results:
                    self.logger.error(f"User feedback missing for item: {item_name}")
                    raise ValueError(f"User feedback missing for item: {item_name}")
                item_metrics[item_name] = {}
                item_level_data = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
                for slice_name, system_decals in slices.items():
                    if slice_name not in self.user_results[item_name]:
                        self.logger.error(f"User feedback missing for slice: {slice_name} in item: {item_name}")
                        raise ValueError(f"User feedback missing for slice: {slice_name} in item: {item_name}")
                    user_decals = self.user_results[item_name][slice_name]
                    system_results, user_results = self.extract_decal_results(system_decals, user_decals)
                    # Calculate slice-level metrics
                    slice_metrics = self.calculate_slice_metrics(system_results, user_results)
                    item_metrics[item_name][slice_name] = slice_metrics
                # Calculate item-level metrics
                item_metrics[item_name]["overall"] = self.calculate_item_metrics(item_level_data)
        except Exception as e:
            self.logger.error(f"Error computing metrics: {e}")
        return item_metrics

    # Extract detection results for both system and user at the decal level 
    @staticmethod
    def extract_decal_results(system_decals: List[Dict[str, Any]], user_decals: List[Dict[str, Any]]):
        system_results = []
        user_results = []
        try:
            for sys_decal, usr_decal in zip(system_decals, user_decals):
                if sys_decal["decal_name"] != usr_decal["decal_name"]:
                    raise ValueError(f"Decal names do not match: {sys_decal['decal_name']} != {usr_decal['decal_name']}")
                system_results.append(sys_decal["detection_result"])
                user_results.append(usr_decal["detection_result"])
        except ValueError as e:
            WatchLogger.get_logger().error(e)
        return system_results, user_results

    # Calculates metrics for a single slice based on the system and user results.
    @staticmethod
    def calculate_slice_metrics(system_results: List[bool], user_results: List[bool]):
        slice_data = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
        for sys_det, usr_det in zip(system_results, user_results):
            if sys_det == usr_det == True:
                slice_data["TP"] += 1
            elif sys_det == usr_det == False:
                slice_data["TN"] += 1
            elif sys_det == True and usr_det == False:
                slice_data["FP"] += 1
            elif sys_det == False and usr_det == True:
                slice_data["FN"] += 1
        # Calculate precision, recall, f1, and accuracy
        accuracy = accuracy_score(user_results, system_results)
        precision = precision_score(user_results, system_results, zero_division=0)
        recall = recall_score(user_results, system_results, zero_division=0)
        f1 = f1_score(user_results, system_results, zero_division=0)
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "TP": slice_data["TP"],
            "TN": slice_data["TN"],
            "FP": slice_data["FP"],
            "FN": slice_data["FN"]
        }

    @staticmethod
    def aggregate_slice_to_item(item_level_data: Dict[str, int], slice_metrics: Dict[str, float]):
        """Aggregates slice-level data (TP, TN, FP, FN) into item-level."""
        item_level_data["TP"] += slice_metrics["TP"]
        item_level_data["TN"] += slice_metrics["TN"]
        item_level_data["FP"] += slice_metrics["FP"]
        item_level_data["FN"] += slice_metrics["FN"]
        return item_level_data

    @staticmethod
    def calculate_item_metrics(item_level_data: Dict[str, int]):
        """Calculates item-level metrics from aggregated slice-level data."""
        total_predictions = item_level_data["TP"] + item_level_data["TN"] + item_level_data["FP"] + item_level_data["FN"]
        if total_predictions == 0:
            item_accuracy = item_precision = item_recall = item_f1 = 0.0
        else:
            item_accuracy = (item_level_data["TP"] + item_level_data["TN"]) / total_predictions
            item_precision = item_level_data["TP"] / (item_level_data["TP"] + item_level_data["FP"]) if (item_level_data["TP"] + item_level_data["FP"]) > 0 else 0.0
            item_recall = item_level_data["TP"] / (item_level_data["TP"] + item_level_data["FN"]) if (item_level_data["TP"] + item_level_data["FN"]) > 0 else 0.0
            item_f1 = 2 * (item_precision * item_recall) / (item_precision + item_recall) if (item_precision + item_recall) > 0 else 0.0
        return {
            "accuracy": item_accuracy,
            "precision": item_precision,
            "recall": item_recall,
            "f1_score": item_f1,
            "TP": item_level_data["TP"],
            "TN": item_level_data["TN"],
            "FP": item_level_data["FP"],
            "FN": item_level_data["FN"]
        }
