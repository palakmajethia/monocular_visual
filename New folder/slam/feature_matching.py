# feature_matching.py - BFMatcher with Lowe's ratio test

import cv2
import numpy as np
from config import MATCHING_PARAMS


class FeatureMatcher:
    """
    Matches ORB descriptors using Brute-Force Hamming distance + Lowe ratio test.

    Key improvements:
    - Ratio threshold tightened to 0.72 (was 0.75) — fewer false positives.
    - Deduplication: if two query descriptors match the same train descriptor,
      keep only the stronger one. Prevents one keypoint being matched twice.
    - Guard against None / empty descriptors before calling knnMatch.
    """

    def __init__(self):
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.ratio = MATCHING_PARAMS["ratio_threshold"]

    def match(self, desc1: np.ndarray, desc2: np.ndarray):
        """
        Match descriptors and apply Lowe's ratio test + deduplication.

        Returns:
            good_matches: list of cv2.DMatch
        """
        if desc1 is None or desc2 is None:
            return []
        if len(desc1) < 2 or len(desc2) < 2:
            return []

        # Ensure correct dtype for Hamming distance
        desc1 = np.array(desc1, dtype=np.uint8)
        desc2 = np.array(desc2, dtype=np.uint8)

        raw = self.matcher.knnMatch(desc1, desc2, k=2)

        good = []
        for pair in raw:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.ratio * n.distance:
                good.append(m)

        # Remove duplicate train indices — keep the match with lowest distance
        good = self._deduplicate(good)
        return good

    def _deduplicate(self, matches):
        """Keep only the best match per train keypoint index."""
        best = {}
        for m in matches:
            tid = m.trainIdx
            if tid not in best or m.distance < best[tid].distance:
                best[tid] = m
        return list(best.values())

    def get_matched_points(self, kp1, kp2, matches):
        """
        Extract pixel coordinates of matched keypoints.

        Returns:
            pts1, pts2: np.ndarray (N, 2) float32
        """
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
        return pts1, pts2

    def draw_matches(self, img1, kp1, img2, kp2, matches, max_draw=60) -> np.ndarray:
        return cv2.drawMatches(
            img1, kp1, img2, kp2, matches[:max_draw], None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
