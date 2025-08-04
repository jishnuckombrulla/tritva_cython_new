import cv2
import numpy as np
import Levenshtein
import time
from skimage.metrics import structural_similarity as ssim


from engine.logger import WatchLogger
from engine.dsp.signal_process import SignalProcess




# Global dictionaries for error messages
ERROR_MESSAGES = {
    "struct_below_threshold": "Structural similarity below threshold",
    "rel_index_threshold_exceeded": "Relative index threshold exceeded",
    "histogram_thresh": "Histogram threshold exceeded",
    "match_below_threshold": "Matching feature below threshold",
    "key_error": "Key error occurred",
    "generic_error": "Error occurred",
    "structural_difference" : "Structural difference exist in the matching image"
}

SUCCESS_MESSAGES = {
    "struct_above_high_threshold": "Structural similarity above high threshold",
    "text_success": "Text similarity success",
    "structure_success": "Structural similarity success",
    "default_success": "Default success",
    "orientation_success": "Orientation success"
}


# Importing the OCR Module:
# from engine.register.optical_reader.optical_reader import CharacterReader
# from engine.register.orientation.get_orientation import ImageOrinetation


class RoiChecker:

    def __init__(self, 
                 structural_thresh:float=0.5, 
                 feature_match_thresh:float=None, 
                 relation_thresh:float=None, 
                 text_similarity:float=None, 
                 histogram_thresh:float=None) -> None:
        # self.dsp = SignalProcess()
        # self.reader = CharacterReader()
        # self.orientation = ImageOrinetation()
        self.structural_thresh = structural_thresh
        self.feature_match_thresh = feature_match_thresh
        self.relation_thresh = relation_thresh
        self.text_thresh = text_similarity 
        self.histogram_thresh = histogram_thresh
        self.logger = WatchLogger.get_logger()



    # Function to show the Images:
    @staticmethod
    def show_image(name, image):
        cv2.imshow(name, cv2.resize(image, (500, 500)))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


    # Function to apply sigmoid normalization
    @staticmethod
    def sigmoid(x, scale=1):
        if x > 2000:
            return 1.0
        else:
            scaled_x = x / scale  # Scale the input value
            return 1 / (1 + np.exp(-scaled_x))


    # Function to normalize the foreground percentage
    @staticmethod
    def normalize_foreground_percentage(foreground_percentage):
        return min(1.0, foreground_percentage / 100.0)



######################################################## Align and Get Orientation #########################################################


    # Main function to allign the decals to the refrence decals:
    def align_and_get_angle(self, input_image, reference_image, feature_match_thresh=0.7):
        try:
            # Convert images to grayscale
            input_gray = cv2.cvtColor(input_image, cv2.COLOR_BGR2GRAY)
            reference_gray = cv2.cvtColor(reference_image, cv2.COLOR_BGR2GRAY)
            # Initialize SIFT detector
            sift = cv2.SIFT_create()
            # Find keypoints and descriptors using SIFT
            kp_input, des_input = sift.detectAndCompute(input_gray, None)
            kp_reference, des_reference = sift.detectAndCompute(reference_gray, None)
            # Initialize FLANN matcher
            index_params = dict(algorithm=1, trees=5)  # FLANN parameters (use KDTree algorithm)
            search_params = dict(checks=50)  # Specifies the number of times the trees in the index should be recursively traversed
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            # Perform KNN matching
            matches = flann.knnMatch(des_input, des_reference, k=2)
            # Lowe's ratio test
            good_matches = []
            for m, n in matches:
                if m.distance < feature_match_thresh * n.distance:
                    good_matches.append(m)
            # Check if we have enough matches to proceed
            if len(good_matches) > 4:
                # Extract location of keypoints from the good matches
                src_pts = np.float32([kp_input[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp_reference[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                # Compute homography matrix using RANSAC algorithm
                H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                # If homography is found, use it to warp the image and calculate the angle of rotation
                if H is not None:
                    # Extract rotation angle from homography matrix
                    theta = -np.arctan2(H[1, 0], H[0, 0]) * 180 / np.pi
                    # Warp the input image to align it with the reference image
                    height, width = reference_image.shape[:2]
                    aligned_image = cv2.warpPerspective(input_image, H, (width, height))
                    return aligned_image, theta, len(good_matches)
                else:
                    return None, None, len(good_matches)
            else:
                return None, None, len(good_matches)
        except Exception as e:
            self.logger.error(f"Error in align_and_get_angle: {e}")
            return None, None, None



############################################################################################################################################

    def relation_check(self, image1, image2):
        try:
            
            # Ensure images have the same size
            try:
                assert image1.shape == image2.shape, "Images must have the same size"
            except AssertionError as e:
                self.logger.error(f"Assertion error: {e}")
                return None  # Return early if the assertion fails
            # Convert images to grayscale
            try:
                gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
                gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
            except cv2.error as e:
                self.logger.error(f"Error converting images to grayscale: {e}")
                return None
            # Calculate absolute difference between images
            try:
                diff = cv2.absdiff(gray1, gray2)
                _, binary_diff = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            except cv2.error as e:
                self.logger.error(f"Error computing absolute difference or thresholding: {e}")
                return None
            # Calculate the foreground percentage
            try:
                foreground_percentage = (cv2.countNonZero(binary_diff) / (binary_diff.shape[0] * binary_diff.shape[1])) * 100
                normalized_percentage = self.normalize_foreground_percentage(foreground_percentage)
            except Exception as e:
                self.logger.error(f"Error calculating foreground percentage: {e}")
                return None
            return normalized_percentage
        except Exception as e:
            self.logger.error(f"General exception in relation_check: {e}")
            return None

    

#########################################################################################################################


    # Function to calculate the similarity between two lists of strings
    def calculate_text_similarity(self, list1, list2, input_image):
        try:
            # If either list is empty, return 0.0
            if not list1 or not list2:
                return 0.0
            # If lists are of different lengths, only compare up to the length of the shorter list
            min_len = min(len(list1), len(list2))
            total_similarity = 0.0  # Variable to accumulate the similarity scores
            # Iterate through both lists and calculate similarity for each pair of strings
            for i in range(min_len):
                string1 = list1[i]
                string2 = list2[i]
                # Calculate the Levenshtein distance between two strings
                distance = Levenshtein.distance(string1, string2)
                # If both strings are not empty, calculate the similarity
                if string1 and string2:
                    max_length = max(len(string1), len(string2))
                    similarity = 1 - (distance / max_length)
                    total_similarity += similarity
                else:
                    # If one of the strings is empty, consider the similarity as 0 for that pair
                    total_similarity += 0.0
            # Calculate the average similarity across all compared pairs
            avg_similarity = total_similarity / min_len
            return avg_similarity
        except Exception as e:
            self.logger.error("Error in calculate_text_similarity:", str(e))
            return 0.0  # Return 0 in case of any error
    

    # Compare texts:
    def text_check(self, image1, image2, input_image):
        try:
            source_text, _ = self.reader._read_text(image1)
            target_text, _ = self.reader._read_text(image2)
            if source_text and not target_text:
                return 0.0
            if not source_text or not target_text:
                return -1.0
            text_similarity = self.calculate_text_similarity(source_text, target_text)
            return text_similarity
        except Exception as e:
            self.logger.error("Error in text_check:", str(e))
            return 0.0  # Return False and 0.0 similarity in case of any error

#################################################################################++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


    


######################################################### Structural Similarity with difference ########################################

    # function to compute difference:  
    def structural_similarity(self, image1, image2, input_image):
        try:
            gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
            # Normalize each image individually
            mean1, std1 = cv2.meanStdDev(gray1)
            normalized1 = (gray1 - mean1) / std1
            mean2, std2 = cv2.meanStdDev(gray2)
            normalized2 = (gray2 - mean2) / std2
            structural_similarity = ssim(normalized1, normalized2, data_range=gray2.max() - gray2.min())
            return structural_similarity
        except Exception as e:
            self.logger.error("Error in structural_similarity:", str(e))
            return False, 0.0  # Return False and 0.0 similarity in case of any error


    # Function to scale and map bounding boxes from input_image to source_image
    def _scale_contours_to_source(self, contours, input_image, source_image):
        try:
            # Calculate scaling factors between input_image (ROI) and source_image
            scale_x = source_image.shape[1] / float(input_image.shape[1])
            scale_y = source_image.shape[0] / float(input_image.shape[0])
            scaled_boxes = []
            for i, c in enumerate(contours):
                area = cv2.contourArea(c)
                if area > 40:  # Filter out small areas
                    x, y, w, h = cv2.boundingRect(c)
                    scaled_x = int(x * scale_x)
                    scaled_y = int(y * scale_y)
                    scaled_w = int(w * scale_x)
                    scaled_h = int(h * scale_y)
                    scaled_boxes.append((scaled_x, scaled_y, scaled_w, scaled_h))
            return scaled_boxes
        except Exception as e:
            self.logger.error("Error in scale_contours_to_source:", str(e))

    # Function to do fuzzy thresholding:
    def apply_fuzz_threshold(self, diff_image, fuzz_percentage):
        try:
            # Normalize difference image to range [0, 255]
            norm_diff = cv2.normalize(diff_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            # Compute the fuzz value (percentage of max difference)
            fuzz_value = int(fuzz_percentage * 255 / 100)
            # Apply fuzz threshold
            _, thresh_image = cv2.threshold(norm_diff, fuzz_value, 255, cv2.THRESH_BINARY_INV)
            return thresh_image
        except Exception as e:
            self.logger.error("Error in apply_fuzz_threshold:", str(e))


    
    def overlay_images(self, background_image: np.ndarray, overlay_image: np.ndarray, alpha: float = 0):
        """
        Overlays overlay_image on top of background_image with a certain transparency.
        Parameters:
            background_image (np.ndarray): The base image.
            overlay_image (np.ndarray): The image to be overlaid.
            alpha (float): The transparency factor for the overlay (0.0 to 1.0).
                        Alpha = 0 means fully background_image, Alpha = 1 means fully overlay_image.
        Returns:
            np.ndarray: The resulting blended image.
        """
        # Ensure both images are the same size
        if background_image.shape != overlay_image.shape:
            raise ValueError("Both images must be of the same size.")
        # Blend the images together: result = alpha * overlay + (1 - alpha) * background
        blended_image = cv2.addWeighted(overlay_image, alpha, background_image, 1 - alpha, 0)

        return blended_image

    # Function to draw the image:
    def draw_boxes_on_image(self, image: np.ndarray, boxes: list, color=(0, 255, 0), thickness=2):
        # Make a copy of the image to draw on
        image_with_boxes = image.copy()
        # Iterate through all boxes and draw them on the image
        for (x, y, width, height) in boxes:
            # Define the top-left and bottom-right points of the rectangle
            top_left = (x, y)
            bottom_right = (x + width, y + height)
            # Draw the rectangle on the image
            cv2.rectangle(image_with_boxes, top_left, bottom_right, color, thickness)
        self.logger.info("Image with bounding boxes drawn")
        return image_with_boxes


    def find_and_localize_difference(self, img1, img2, threshold=30):
        # Ensure both images are the same size and type
        if img1.shape != img2.shape:
            raise ValueError("Both images must have the same dimensions and channels.")
        # Compute the absolute difference between the two images
        diff = cv2.absdiff(img1, img2)
        # Convert the difference image to grayscale
        gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        # Apply thresholding to create a binary difference mask
        _, diff_mask = cv2.threshold(gray_diff, threshold, 255, cv2.THRESH_BINARY)
        # Find contours on the difference mask
        contours, _ = cv2.findContours(diff_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Create a copy of one of the input images to draw bounding boxes
        localized_img = img1.copy()
        # Draw bounding boxes around detected differences
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(localized_img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        return diff_mask, localized_img

    # Function to do structura Similarity
    def structural_difference(self, reference_image:np.ndarray, input_image:np.ndarray, source_image:np.ndarray):
        try:
            gray_image1 = cv2.cvtColor(reference_image, cv2.COLOR_BGR2GRAY)
            gray_image2 = cv2.cvtColor(input_image, cv2.COLOR_BGR2GRAY)
            (score, diff) = ssim(gray_image1, gray_image2, full=True)
            diff = (diff * 255).astype("uint8")
            difference, loc = self.find_and_localize_difference(reference_image, input_image)
            # thresh = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
            thresh = self.apply_fuzz_threshold(diff, fuzz_percentage=10)
            self.show_image("Diff",thresh)
            self.show_image("difference",difference)
            self.show_image("loc", loc)
            contours = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = contours[0] if len(contours) == 2 else contours[1]
            img_cont = cv2.drawContours(input_image, contours, -1, (0,0,255), 2)
            scaled_boxes = self._scale_contours_to_source(contours, input_image, source_image)
            image = self.draw_boxes_on_image(source_image, scaled_boxes)
            return score
        except Exception as e:
            self.logger.error("Error in structural_difference:", str(e))
            return False, 0.0  # Return False and 0.0 similarity in case of any error


#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ Noise Checker +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

    # Function to do comparison with Histogram:
    def compare_images_with_histogram(self, image1, image2, input_source, method=cv2.HISTCMP_INTERSECT):
        try:
            # Convert images to grayscale
            gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
            # Calculate histograms
            hist1 = cv2.calcHist([gray1], [0], None, [256], [0, 256])
            hist2 = cv2.calcHist([gray2], [0], None, [256], [0, 256])
            # Normalize histograms
            hist1 = cv2.normalize(hist1, hist1).flatten()
            hist2 = cv2.normalize(hist2, hist2).flatten()
            # Compare histograms using the specified method
            hist_similarity1  = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CHISQR)
            hist_similarity2  = cv2.compareHist(hist1, hist2, cv2.HISTCMP_BHATTACHARYYA)
            return hist_similarity2
        except Exception as e:
            self.logger.error("Error in compare_images_with_histogram:", str(e))
            




# ======================================================  Histogram Normalization =================================================== #

    def hist_normaliztion(self,image1,image2):
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray_image_1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
            gray_image_2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
            clahe_image_1 = clahe.apply(gray_image_1)
            clahe_image_2 = clahe.apply(gray_image_2)
            return clahe_image_1, clahe_image_2
        except Exception as e:
            self.logger.error("Error in hist_normaliztion:", str(e))
    

# ====================================================================================================================================
        
    # The main function to check the ROIs:
    def check_roi(self, source_image:np.ndarray, target_image:np.ndarray, input_image:np.ndarray, filters=None):
        try:
            target_image_alligned, angle, _  = self.align_and_get_angle(target_image, source_image)
        except Exception as e:
            self.logger.error("Error in Aligning Decal Images:", str(e))
        module_results = {}
        try:
            start_time = time.time()  # Start time of the function
            # If no filters are specified, use all available filters
            if filters is None or len(filters) == 0:
                filters = [ "Structural_similarity","Relation","Histogram",]
            # Dictionary mapping filter names to function calls
            filter_map = {
                "Text": self.text_check,
                "Structural_similarity": self.structural_difference,
                "Relation": self.relation_check,
                "Histogram": self.compare_images_with_histogram,
            }
            # Iterate over the specified filters and apply them
            for filter_name in filters:
                if filter_name in filter_map:
                    filter_start_time = time.time()
                    # Call the corresponding function for the filter
                    result = filter_map[filter_name](source_image, target_image_alligned, input_image)
                    # Time taken for this filter
                    filter_time = round(time.time() - filter_start_time, 2)
                    # Save result and execution time for the filter
                    module_results[filter_name] = {
                        "Result": result,
                        "Execution_time": filter_time
                    }
                else:
                    print(f"Warning: Filter {filter_name} is not recognized and will be skipped.")
            # Main function to calculate the overall score:
            total_score, message = self.calculate_total_score(module_results,angle)
            # Record the total time taken for the check
            total_time = round(time.time() - start_time, 2)
            module_results["Total time"] = total_time
            # Return the total score and message
            return total_score, message
        except Exception as e:
            # Log the exception for debugging,  
            self.logger.error("Error in check_roi:", str(e))
            return 0.0  # Return 0.0 in case of any error

###################################################################################################################################################


    # Function to do the Calculation:
    def calculate_total_score(self, module_results,angle,
                            struct_threshold=0.8,
                            high_struct_threshold=0.95,
                            text_threshold=0.7,
                            match_threshold=50,
                            rel_index_threshold=0.7,
                            histogram_thresh=0.2,
                            angle_threshold=2):
        log_messages = []
        try:
            # Text Similarity:
            text_similarity = module_results.get("Text", {}).get("Result", 0)
            self.logger.info(f"Text Similarity: {text_similarity}")
            if text_similarity > text_threshold:
                log_messages.append(f"{SUCCESS_MESSAGES['text_success']}{text_similarity}")
            # # Structural Similarity:
            struct_similarity = module_results.get("Structural_similarity", {}).get("Result", (0,))[0]
            self.logger.info(f"Structural Similarity: {struct_similarity}")
            difference_image = module_results.get("Structural_similarity", {}).get("Result", (0, ))[1]
            difference_threshold = 253
            # struct_similarity = module_results.get("Structural_similarity", {}).get("Result",0)
            if struct_similarity <= struct_threshold:
                log_messages.append(f"{ERROR_MESSAGES['struct_below_threshold']}{struct_similarity}")
                return 0.0, log_messages
            # If structural similarity is above the threshold, check the other conditions
            else:
                # Check if structural similarity is above high threshold
                if struct_similarity >= high_struct_threshold:
                    log_messages.append(f"{SUCCESS_MESSAGES['struct_above_high_threshold']}{struct_similarity}")
                # Check if there is any structural difference in the image
                if np.all(difference_image < difference_threshold):  
                    log_messages.append(ERROR_MESSAGES["structural_difference"])
                    return 0.0, log_messages
                # Relative Index:
                relative_index = module_results.get("Relation", {}).get("Result", 0)
                if relative_index >= rel_index_threshold:
                    log_messages.append(f"{ERROR_MESSAGES['rel_index_threshold_exceeded']}{relative_index}")
                    return 0.0, log_messages
                # Histogram:
                histogram = module_results.get("Histogram", {}).get("Result", 0)
                if histogram <= histogram_thresh:
                    perfect_match = module_results.get("Matching_feature", {}).get("Result", 0)
                    if perfect_match <= match_threshold:
                        log_messages.append(f"{ERROR_MESSAGES['match_below_threshold']} Histogram: {histogram}, Perfect Match: {perfect_match}")
                        return 0.0, log_messages
                # Orientation:
                tilt_direction = "left" if angle < 0 else "right"
                text = f"The decal is tilted {abs(angle)} degrees to the {tilt_direction}"
                print(text)
                if abs(angle) <= angle_threshold:
                    log_messages.append(text)
            # Default Success:
            log_messages.append(SUCCESS_MESSAGES["default_success"])
            return 1.0, log_messages
        except KeyError as ke:
            log_messages.append(ERROR_MESSAGES["key_error"] + str(ke))
            return 0.0, log_messages
        except Exception as e:
            log_messages.append(ERROR_MESSAGES["generic_error"] + str(e))
            return 0.0, log_messages

