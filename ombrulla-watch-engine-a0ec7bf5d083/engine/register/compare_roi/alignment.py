

import time
import cv2 as cv
import logging
import numpy as np
from typing import Tuple, Optional, List
from skimage.metrics import structural_similarity as ssim  # SSIM for image similarity



class ImageAligner:
    
    @staticmethod
    def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3 and image.shape[2] == 3:
            return cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        return image
    
    
    @staticmethod
    def extract_features(image: np.ndarray) -> Tuple[list, np.ndarray]:
        sift = cv.SIFT_create()
        return sift.detectAndCompute(image, None)

    @staticmethod
    def match_features(des1: np.ndarray, des2: np.ndarray, thresh: float) -> list:
        if des1 is None or des2 is None or len(des1) < 1 or len(des2) < 1:
            return []
        flann = cv.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
        matches = flann.knnMatch(np.float32(des1), np.float32(des2), k=2)
        return [m for m, n in matches if m.distance < thresh * n.distance]

    @staticmethod
    def compute_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> Optional[np.ndarray]:
        if len(src_pts) < 4 or len(dst_pts) < 4:
            return None
        H, _ = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)
        return H

    # Function to calculate the homography:
    @staticmethod
    def calculate_rotation_angle(H: Optional[np.ndarray]) -> Optional[float]:
        if H is None:
            return None
        return -np.arctan2(H[1, 0], H[0, 0]) * 180 / np.pi

    # Warp the input image using the homography matrix.
    @staticmethod
    def warp_image(input_image: np.ndarray, H: np.ndarray, dimensions: Tuple[int, int], logger: logging) -> Optional[np.ndarray]:
        try:
            if H is None:
                return None
            return cv.warpPerspective(input_image, H, dimensions)
        except Exception as e:
            logger.info(f"Error During transformation:{str(e)}")
            return input_image
    
    # Check if the aligned image is similar to the reference using SSIM .
    @staticmethod
    def is_aligned_well(reference: np.ndarray, aligned: np.ndarray, threshold: float = 0.50) -> bool:
        reference_gray = ImageAligner.convert_to_grayscale(reference)
        aligned_gray = ImageAligner.convert_to_grayscale(aligned)
        score, _ = ssim(reference_gray, aligned_gray, full=True)
        return score >= threshold

    @staticmethod
    def align_and_get_angle(input_image: np.ndarray, reference_images: List[np.ndarray], logger: logging, feature_match_thresh: float = 0.7) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[float], int]:
        try:
            start_time = time.time()
            input_gray = ImageAligner.convert_to_grayscale(input_image)
            kp_input, des_input = ImageAligner.extract_features(input_gray)
            if des_input is None or len(des_input) == 0:
                logger.warning("No features detected in input image.")
                return input_image, None, None, 0

            precomputed_features = []
            for reference_image in reference_images:
                reference_gray = ImageAligner.convert_to_grayscale(reference_image)
                kp_reference, des_reference = ImageAligner.extract_features(reference_gray)
                if des_reference is not None and len(des_reference) > 0:
                    precomputed_features.append((reference_image, kp_reference, des_reference))

            best_reference = None
            best_aligned = None
            best_theta = None
            max_good_matches = 0
            best_ssim = 0

            for ref_img, kp_reference, des_reference in precomputed_features:
                good_matches = ImageAligner.match_features(des_input, des_reference, feature_match_thresh)
                if len(good_matches) > 4:
                    src_pts = np.float32([kp_input[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                    dst_pts = np.float32([kp_reference[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                    H = ImageAligner.compute_homography(src_pts, dst_pts)
                    if H is not None:
                        theta = ImageAligner.calculate_rotation_angle(H)
                        height, width = ref_img.shape[:2]
                        aligned_image = ImageAligner.warp_image(input_image, H, (width, height), logger)
                        if aligned_image is not None:
                            ssim_score, _ = ssim(ImageAligner.convert_to_grayscale(ref_img), ImageAligner.convert_to_grayscale(aligned_image), full=True)
                            if len(good_matches) > max_good_matches or (len(good_matches) == max_good_matches and ssim_score > best_ssim):
                                max_good_matches = len(good_matches)
                                best_reference = ref_img
                                best_aligned = aligned_image
                                best_theta = theta
                                best_ssim = ssim_score
            
            elapsed_time = time.time() - start_time
            if best_reference is not None and best_aligned is not None:
                # logger.info(f"Best reference found with {max_good_matches} keypoints and SSIM: {best_ssim:.4f}")
                return best_aligned, best_reference, best_theta, max_good_matches
            logger.warning(f"No suitable reference found. Time taken: {elapsed_time:.4f} seconds.")
            return input_image, None, None, 0
        except Exception as e:
            logger.error(f"Error during alignment: {e}")
            return None, None, None, 0
        

    @staticmethod
    def overlay_images(background_image: np.ndarray, overlay_image: np.ndarray):
        # Ensure both images are the same size
        if background_image.shape != overlay_image.shape:
            raise ValueError("Both images must be of the same size.")
        # Blend the images together: result = alpha * overlay + (1 - alpha) * background
        blended_image = cv.addWeighted(src1=overlay_image, src2=background_image ,alpha=0.5, beta=0.5, gamma=0.0)
        cv.imshow("Blended Image", cv.resize(blended_image, (700,700)))
        cv.waitKey(0)
        cv.destroyAllWindows()