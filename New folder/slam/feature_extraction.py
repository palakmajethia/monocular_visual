# feature_extraction.py - ORB keypoint detection and descriptor extraction

import cv2
import numpy as np
from config import ORB_PARAMS


class FeatureExtractor:
    """
    Detects ORB keypoints and computes binary descriptors.

    Key improvements over baseline:
    - Higher feature count (3000) for texture-poor / webcam scenes.
    - Lower FAST threshold (10) to detect weaker corners.
    - Smaller edgeThreshold (19) to capture features near frame borders.
    - HARRIS_SCORE for more geometrically stable keypoints.
    - Explicit grayscale + CLAHE contrast enhancement before detection,
      which significantly helps on dim or low-contrast webcam input.
    """

    def __init__(self):
        self.orb = cv2.ORB_create(
            nfeatures=ORB_PARAMS["nfeatures"],
            scaleFactor=ORB_PARAMS["scaleFactor"],
            nlevels=ORB_PARAMS["nlevels"],
            edgeThreshold=ORB_PARAMS["edgeThreshold"],
            fastThreshold=ORB_PARAMS["fastThreshold"],
            scoreType=ORB_PARAMS["scoreType"],
            patchSize=ORB_PARAMS["patchSize"],
            WTA_K=ORB_PARAMS["WTA_K"],
        )
        # CLAHE equalises local contrast — helps on webcam / indoor scenes
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def extract(self, frame: np.ndarray):
        """
        Detect keypoints and compute descriptors.

        Args:
            frame: BGR or grayscale image.

        Returns:
            keypoints: list of cv2.KeyPoint
            descriptors: np.ndarray (N, 32) uint8, or None if no features found.
        """
        gray = self._to_gray(frame)
        gray = self.clahe.apply(gray)   # enhance local contrast

        keypoints, descriptors = self.orb.detectAndCompute(gray, None)

        # Filter out very weak keypoints (low Harris response)
        if keypoints:
            keypoints, descriptors = self._filter_weak(keypoints, descriptors)

        return keypoints, descriptors

    def _to_gray(self, frame: np.ndarray) -> np.ndarray:
        if len(frame.shape) == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def _filter_weak(self, keypoints, descriptors, min_response: float = 5.0):
        """Drop keypoints with a Harris response below min_response."""
        if descriptors is None:
            return keypoints, descriptors
        pairs = [(kp, d) for kp, d in zip(keypoints, descriptors)
                 if kp.response >= min_response]
        if not pairs:
            return keypoints, descriptors  # keep all if filter removes everything
        kps, descs = zip(*pairs)
        return list(kps), np.array(descs)

    def draw_keypoints(self, frame: np.ndarray, keypoints) -> np.ndarray:
        return cv2.drawKeypoints(
            frame, keypoints, None,
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )
