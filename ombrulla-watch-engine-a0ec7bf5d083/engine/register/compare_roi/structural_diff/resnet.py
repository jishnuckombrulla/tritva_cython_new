# Importing the Packages: 
from engine.logger import WatchLogger
from engine.config import RESNET_WEIGHT

# Importing the Libraries:
import os 
import time
import torch
import numpy as np
from PIL import Image
from torchvision import models, transforms




class ResnetDiff:
    
    def __init__(self) -> None:
        self.logger = WatchLogger.get_logger()
        self.weights_path = RESNET_WEIGHT
        self.model = self._load_or_download_weights()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])
    
    
    # Function to load the model:
    def _load_or_download_weights(self):
        """
        Load the ResNet model with weights. Download if weights don't exist.
        """
        start_time = time.time()
        if os.path.exists(self.weights_path):
            self.logger.info(f"Loading ResNet weights from {self.weights_path} Time taken {round(time.time()-start_time, 2)}")
            model = models.resnet50(weights=None)
            model.load_state_dict(torch.load(self.weights_path))
        else:
            self.logger.info("Downloading ResNet weights...")
            model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            torch.save(model.state_dict(), self.weights_path)
            self.logger.info(f"Weights downloaded and saved to {self.weights_path} Time taken {round(time.time()-start_time, 2)}")
        model = torch.nn.Sequential(*list(model.children())[:-1])
        model.eval()
        # Check for CUDA and move model accordingly
        if torch.cuda.is_available():
            model = model.cuda()
            self.logger.info("Resnet Model moved to CUDA.")
        else:
            self.logger.info("CUDA not available. Using CPU.")
        return model
        
        
    # Function to do Vector Comparison:
    def vector_comparison(self, source_image: np.ndarray, input_image: np.ndarray):
        # Ensure the input images are PIL Images
        if isinstance(source_image, np.ndarray):
            source_image = Image.fromarray(source_image)
        if isinstance(input_image, np.ndarray):
            input_image = Image.fromarray(input_image)
        # Transform input images and move them to the same device as the model
        img1_tensor = self.transform(source_image).unsqueeze(0).to(self.device)  # Add batch dimension and move to device
        img2_tensor = self.transform(input_image).unsqueeze(0).to(self.device)
        # Get feature vectors
        with torch.no_grad():  # Disable gradient computation
            feat1 = self.model(img1_tensor).view(-1)  # Flatten feature vector
            feat2 = self.model(img2_tensor).view(-1)
        # Calculate cosine similarity
        similarity = torch.nn.functional.cosine_similarity(feat1.unsqueeze(0), feat2.unsqueeze(0))
        return similarity.item()

            