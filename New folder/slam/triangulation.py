# triangulation.py - Triangulate matched 2D points into 3D map points

import cv2
import numpy as np
from pose_estimation import build_intrinsic_matrix
from config import TRIANGULATION_PARAMS


class Triangulator:
    """
    Triangulates 3D points from two camera views via cv2.triangulatePoints (DLT).

    Key improvements:
    - All inputs explicitly cast to float64 and reshaped before the call.
    - Projection matrices validated to be (3, 4).
    - Points validated to be (2, N) contiguous float64.
    - Homogeneous division guarded against near-zero w values.
    - Depth filter applied in camera-1 frame to remove behind-camera points.
    """

    def __init__(self):
        self.K = build_intrinsic_matrix()
        self.min_depth = TRIANGULATION_PARAMS["min_depth"]
        self.max_depth = TRIANGULATION_PARAMS["max_depth"]

    def triangulate(
        self,
        R1: np.ndarray, t1: np.ndarray,
        R2: np.ndarray, t2: np.ndarray,
        pts1: np.ndarray, pts2: np.ndarray,
    ) -> np.ndarray:
        """
        Args:
            R1, t1: Camera 1 pose — R (3,3), t (3,1).
            R2, t2: Camera 2 pose — R (3,3), t (3,1).
            pts1, pts2: Matched 2D points (N, 2).

        Returns:
            points_3d: Valid 3D points (M, 3).
        """
        if len(pts1) < 4 or len(pts2) < 4:
            return np.empty((0, 3))

        # Enforce shapes and dtype
        R1 = np.array(R1, dtype=np.float64).reshape(3, 3)
        t1 = np.array(t1, dtype=np.float64).reshape(3, 1)
        R2 = np.array(R2, dtype=np.float64).reshape(3, 3)
        t2 = np.array(t2, dtype=np.float64).reshape(3, 1)

        # Projection matrices P = K @ [R | t], shape (3, 4)
        P1 = self.K @ np.hstack([R1, t1])
        P2 = self.K @ np.hstack([R2, t2])

        # Points must be (2, N) float64 — cv2.triangulatePoints is strict
        pts1_T = np.asarray(pts1, dtype=np.float64).reshape(-1, 2).T  # (2, N)
        pts2_T = np.asarray(pts2, dtype=np.float64).reshape(-1, 2).T  # (2, N)

        # Triangulate → homogeneous (4, N)
        pts_4d = cv2.triangulatePoints(P1, P2, pts1_T, pts2_T)

        # Safe homogeneous → Euclidean division
        w = pts_4d[3]
        valid_w = np.abs(w) > 1e-7
        pts_4d = pts_4d[:, valid_w]
        if pts_4d.shape[1] == 0:
            return np.empty((0, 3))

        pts_3d = (pts_4d[:3] / pts_4d[3]).T  # (N, 3)

        return self._filter_by_depth(pts_3d, R1, t1)

    def _filter_by_depth(self, pts_3d, R, t):
        """Keep only points with valid positive depth in camera 1's frame."""
        pts_cam = (R @ pts_3d.T + t).T   # transform to camera frame
        depth = pts_cam[:, 2]

        # Strict positive depth + range filter
        valid = (depth > self.min_depth) & (depth < self.max_depth)

        # Remove NaN / Inf
        valid &= np.isfinite(pts_3d).all(axis=1)

        # Remove points behind camera (negative Z in camera frame)
        valid &= pts_cam[:, 2] > 0

        # Additional: remove points with extreme lateral spread relative to depth
        # (ratio filter — catches triangulation artifacts at near-parallel rays)
        pts_valid = pts_3d[valid]
        if len(pts_valid) == 0:
            return pts_valid
        pts_cam_valid = pts_cam[valid]
        ratio = np.linalg.norm(pts_cam_valid[:, :2], axis=1) / (pts_cam_valid[:, 2] + 1e-8)
        keep = ratio < 10.0   # discard points more than 10× off-axis
        return pts_valid[keep]
