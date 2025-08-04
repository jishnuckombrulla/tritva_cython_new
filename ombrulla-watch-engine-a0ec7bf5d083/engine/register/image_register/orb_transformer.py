import cv2
import numpy as np

from engine.logger import WatchLogger


class OrbAlliner:
    def __init__(self):
        self.logger = WatchLogger.get_logger()

    def align_images(self, source_image:np.ndarray, input_image:np.ndarray, match_threshold=0.50, max_displacement = 100):
        try:
            """
            Aligns img2 to img1 using ORB keypoints and perspective transformation.
            Args:
                img1 (numpy.ndarray): The reference image.
                img2 (numpy.ndarray): The image to align to the reference.
                match_threshold (float): Threshold for filtering good matches (lower means stricter).
            Returns:
                numpy.ndarray: The aligned version of img2.
            """
            # Initialize ORB detector
            orb = cv2.ORB_create(nfeatures=5000)
            source_image_GREY = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)
            input_image_GREY = cv2.cvtColor(input_image, cv2.COLOR_BGR2GRAY)
            # Detect keypoints and descriptors
            keypoints1, descriptors1 = orb.detectAndCompute(source_image_GREY, None)
            keypoints2, descriptors2 = orb.detectAndCompute(input_image_GREY, None)
            # Match features using BFMatcher
            bf = cv2.BFMatcher(cv2.NORM_HAMMING)
            matches = bf.knnMatch(descriptors1, descriptors2, k=2)
            # Filter good matches based on threshold
            good_matches = [m for m, n in matches if m.distance < match_threshold * n.distance]
            if len(good_matches) < 4:
                raise ValueError("Not enough good matches to compute homography.")
            # Extract point coordinates from the matches
            points1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches])
            points2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches])
            # Compute homography matrix
            H, _ = cv2.findHomography(points2, points1, cv2.RANSAC)
            # Warp img2 to align with img1
            height, width = source_image.shape[:2]
            corners = np.float32([[0,0], [width, 0], [width, height], [0, height]]).reshape(-1,1,2)
            transform_cornors = cv2.perspectiveTransform(corners, H)

            # compute the dispaclement corner:
            displacement = np.linalg.norm(transform_cornors - corners, axis=2).flatten()
            max_cornors = np.max(displacement)
            if max_cornors > max_displacement:
                self.logger.info(f"Orb Transformation is not possible diplacement {max_cornors} threshold is {max_displacement}")
                return input_image
            aligned_img = cv2.warpPerspective(input_image, H, (width, height))
            return aligned_img
        except Exception as e:
            self.logger.info(f"Failed to do ORB {str(e)} ")
            return input_image

