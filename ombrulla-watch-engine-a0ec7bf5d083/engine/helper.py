import os
import requests
import zipfile
import argparse
import logging
from io import BytesIO


# Set up logging:
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
from config import MQTT_BROKER, DB

# Code to use :
# python engine/helper.py --model SkyLift  --folder storage 

# Base URL for downloading the zip file:
BASE_URL = f"http://{MQTT_BROKER}:6061/{DB}/vision/model/download/"


def handle_vision_data(model_name, storage_folder="storage"):
    try:
        # Construct the full URL by appending the model name to the base URL
        zip_url = f"{BASE_URL}{model_name}"
        # Ensure storage folder exists, create if not
        model_folder = os.path.join(storage_folder, model_name)
        os.makedirs(model_folder, exist_ok=True)
        # Download the zip file into memory (without saving it)
        response = requests.get(zip_url, stream=True)
        if response.status_code == 200:
            # Use BytesIO to handle the zip file in memory
            zip_file = BytesIO(response.content)
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                # Extract all files to the storage folder
                zip_ref.extractall(model_folder)
                logger.info(f"Files extracted to {model_folder}")
        else:
            logger.error(f"Failed to download file from {zip_url}. Status code: {response.status_code}")
    except Exception as e:
        logger.error(f"Error extracting and saving file: {e}")




if __name__ == "__main__":
    # Create an argument parser
    parser = argparse.ArgumentParser(description="Download and extract zip file from endpoint and save it in storage folder.")
    # Add arguments for the model name and storage folder
    parser.add_argument("--model", required=True, help="The model name to download (e.g., powerreach).")
    parser.add_argument("--folder", default="storage", help="The folder to save the extracted files.")
    # Parse the arguments
    args = parser.parse_args()
    # Call the function with the provided arguments
    handle_vision_data(args.model, args.folder)