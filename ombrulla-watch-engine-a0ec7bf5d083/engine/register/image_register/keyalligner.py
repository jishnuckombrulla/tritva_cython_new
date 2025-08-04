
# Importing the Modules:
from .affine_ransac import Ransac
from .affine_transform import Affine
from engine.logger import WatchLogger


# Importing the Packages:
import cv2 as cv
import time 
import pickle
import numpy as np



RATIO = 0.9


class Align():

    def __init__(self):
        self.logger = WatchLogger.get_logger()
        self.sift = cv.SIFT_create(nfeatures = 5000)  # Create SIFT object once


    # Function to show the Image:
    def show_image_cv2(self, image, title='Image'):
        cv.imshow(title, cv.resize(image,(500, 500)))
        cv.waitKey(0)
        cv.destroyAllWindows()


    # Get KeyPoints and Discriptors:
    def load_features(self, pickle_path):
        try:
            with open(pickle_path, 'rb') as f:
                data = pickle.load(f)
            keypoints_data = data['keypoints']
            # Reconstruct keypoints:
            keypoints = [cv.KeyPoint(x=point[0], y=point[1], size=point[2], angle=point[3],
                                    response=point[4], octave=int(point[5]), class_id=int(point[6]))
                        for point in keypoints_data]
            descriptors = data['descriptors']
            return keypoints, descriptors
        except Exception as e:
            self.logger.error(f"Error loading features: {e}")
            return None, None

    
    # Function to Extract KeyPoints using Moving Window manner:
    def extract_points(self, image: np.ndarray, tile_size: int = 1024, overlap: int = 2):
        # Convert image to grayscale if it's in color
        if len(image.shape) == 3:
            image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        keypoints_list, descriptors_list = [], []
        height, width = image.shape[:2]
        # If the image size is smaller than the tile size, process the entire image as a single tile
        if height < tile_size or width < tile_size:
            kp, desc = self.sift.detectAndCompute(image, None)
            if desc is not None:
                keypoints_list.extend(kp)  # Append each keypoint directly
                descriptors_list.append(desc)  # Append the descriptors
        else:
            # Iterate over the image in a grid pattern with overlap
            for y in range(0, height, tile_size - overlap):
                for x in range(0, width, tile_size - overlap):
                    # Define the tile region with overlap
                    tile = image[y:y + tile_size, x:x + tile_size]
                    if tile.shape[0] < 20 or tile.shape[1] < 20:
                        continue  # Skip tiles that are too small
                    kp, desc = self.sift.detectAndCompute(tile, None)
                    if desc is None:
                        continue  # Skip tiles with no keypoints
                    # Adjust keypoint coordinates relative to the original image
                    for point in kp:
                        point.pt = (point.pt[0] + x, point.pt[1] + y)
                    # Store the keypoints and descriptors
                    keypoints_list.extend(kp)  # Append each keypoint directly
                    descriptors_list.append(desc)  # Append the descriptors
        # Combine all descriptors from each tile
        all_descriptors = np.vstack(descriptors_list) if descriptors_list else np.empty((0, 128))
        # Convert keypoints to NumPy array format (optional, for consistency)
        all_keypoints = np.array([[kp.pt[0], kp.pt[1]] for kp in keypoints_list], dtype=np.float32)
        all_keypoints_transpose = all_keypoints.T
        return all_descriptors, all_keypoints_transpose, all_keypoints


    # Function to save the KeyPoints and Discriptors:
    def extract_SIFT(self, image:np.ndarray, pickels=None):
        ''' EXTRACT_SIFT
            Extract SIFT descriptors from the given image.
            Input argument:
            - img : the image to be processed
            Output:
            -kp : positions of key points where descriptors are extracted
            - desc : all SIFT descriptors of the image, its dimension
            will be n by 128 where n is the number of key points
        '''
        if pickels is not None:
            # Load SIFT features from the pickle file
            kp, desc = self.load_features(pickels)
            if kp is None or desc is None:
                self.logger.error(f"Failed to load SIFT features from pickle file: {pickels}")
            kp = np.array([p.pt for p in kp]).T
            return kp, desc
        img_grey = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        desc, kp, _ = self.extract_points(img_grey)
        return kp, desc

    

    # Function to get the matching:
    def match_flann(self, descriptors1, keypoints1, descriptors2, keypoints2):
        # Match descriptors using FLANN-based matcher
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(descriptors1, descriptors2, k=2)
        # Apply Lowe's ratio test
        good_matches = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)
        # Extract the matched keypoints
        points1 = np.float32([keypoints1[m.queryIdx] for m in good_matches])
        points2 = np.float32([keypoints2[m.trainIdx] for m in good_matches])
        return points1, points2, len(good_matches)
    

    # Compute the homography matrix
    def find_homography(self, refrence_image:np.ndarray, input_image:np.ndarray, points2, points1):
        H, mask = cv.findHomography(points1, points2, cv.RANSAC, 5.0)
        height, width = refrence_image.shape[:2]
        aligned_img = cv.warpPerspective(input_image, H, (width, height))
        return aligned_img, H


    
    # Main function to Improve the Accuracy:
    def align_image(self, reference_image:np.ndarray, input_image:np.ndarray, reference_pickel=None, input_keypoints=None, input_descriptors=None):
        try:
            # Initialize timing variables
            sift_extraction_time = 0
            sift_matching_time = 0
            affine_matrix_time = 0
            image_warping_time = 0
            start_time = time.time()  # Record start time
            if input_keypoints is None or input_descriptors is None:
                input_keypoints, input_descriptors = self.extract_SIFT(input_image)
            if input_keypoints is None or input_descriptors is None:
                self.logger.error("Failed to ectract the SIFT.")
                return None, None
            # source image and target image respectively:
            target_keypoints, target_descriptors = self.extract_SIFT(reference_image, reference_pickel)
            sift_extraction_time = time.time() - start_time  # Calculate time taken for SIFT extraction
            # Check if SIFT extraction succeeded
            if input_keypoints is None or input_descriptors is None or target_keypoints is None or target_descriptors is None:
                self.logger.error("SIFT feature extraction failed for one of the images.")
                
            # Obtain the index of corresponding points:
            start_time = time.time()  # Record start time
            source_point, target_point, good_match = self.match_flann(target_descriptors, target_keypoints.T, input_descriptors, input_keypoints.T)
            sift_matching_time = time.time() - start_time  # Calculate time taken for SIFT matching
            # Check if matching succeeded
            if source_point is None or target_point is None:
                self.logger.error("SIFT matching failed to find corresponding points.")
            # Compute the affine transformation matrix:
            start_time = time.time()  # Record start time
            # print("Affine_Input: ", kp_s.shape, kp_t.shape, fit_pos.shape)
            alligned , M = self.find_homography(reference_image, input_image, source_point, target_point)
            affine_matrix_time = time.time() - start_time  # Calculate time taken for affine matrix computation
            # Check if affine matrix computation succeeded
            if M is None:
                self.logger.error("Failed to compute the affine transformation matrix.")
            # Warp the source image and display result:
            start_time = time.time()  # Record start time, \n
            # alligned = self.warp_image(input_image, reference_image, M)
            image_warping_time = time.time() - start_time  # Calculate time taken for image warping
            # Check if warp image function succeeded
            if alligned is None:
                self.logger.error("Image warping failed.")
            # Log the accumulated times
            self.logger.info("Processing times - SIFT extraction: %s, SIFT matching: %s, Affine matrix: %s, Image warping: %s",
                            str(round(sift_extraction_time, 2)),
                            str(round(sift_matching_time, 2)),
                            str(round(affine_matrix_time, 2)),
                            str(round(image_warping_time, 2)))
            return alligned, good_match
        except Exception as e:
            self.logger.error("An error occurred during image alignment:", e)
            return None, None
        


