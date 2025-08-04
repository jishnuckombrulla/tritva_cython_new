import logging
import os
from datetime import date

class WatchLogger:
    
    _instance = None  # Class variable to hold the singleton instance

    @staticmethod
    
    def get_logger():
        """Static method to fetch the logger instance"""
        if WatchLogger._instance is None:
            WatchLogger()
        return WatchLogger._instance


    def __init__(self, log_file=f'{date.today()}_app.log'):
        """Virtually private constructor"""
        if WatchLogger._instance is not None:
            raise Exception("This class is a singleton!")
        else:
            WatchLogger._instance = self._create_logger(log_file)

    
    def _create_logger(self, log_file):
        """Creates and configures the logger"""
        logger = logging.getLogger('engine.logger')
        logger.setLevel(logging.INFO)  
        logger.propagate = False
        if not logger.handlers:
            log_dir = os.path.join(os.getcwd(), "loggers")
            if not os.path.exists(log_dir):
                os.makedirs(log_dir)  # Ensure log directory exists
            log_file_path = os.path.join(log_dir, log_file)
            file_handler = logging.FileHandler(log_file_path)
            file_handler.setLevel(logging.INFO)
            # Create a formatter and set it for the file handler
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(module)s - line %(lineno)d - %(message)s')
            file_handler.setFormatter(formatter)
            # Add the file handler to the logger
            logger.addHandler(file_handler)
        return logger


