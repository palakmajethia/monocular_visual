# scale_estimator.py - Relative scale recovery for monocular SLAM
#
# Monocular SLAM has an inherent scale ambiguity: the translation recovered
# from the Essential Matrix is unit-normalised (||t|| = 1). This means each
# frame pair gives a pose up to an unknown scale factor.
#
# Strategy used here: median depth consistency
# ─────────────────────────────────────────────
# Given two consecutive triangulations (frame k-1→k and frame k→k+1),
# the 3D points from the first triangulation can be re-projected into the
# second camera pair. The ratio of median depths gives the relative scale
# that makes the two reconstructions consistent.
#
# This is a lightweight alternative to IMU fusion or known-size objects.
# It works well when the scene has sufficient depth variation and the
# camera moves with a reasonable baseline.

import numpy as np


class ScaleEstimator:
    """
    Estimates the scale factor between consecutive monocular frame pairs
    using median depth consistency of triangulated points.

    Usage:
        se = ScaleEstimator()
        scale = se.estimate(pts3d_prev, pts3d_curr, R, t)
        t_scaled = t * scale
    """

    def __init__(self, min_points: int = 8, scale_clip: float = 5.0):
        """
        Args:
            min_points: Minimum 3D points needed for a reliable estimate.
            scale_clip: Maximum allowed scale ratio (clips outlier estimates).
        """
        self.min_points = min_points
        self.scale_clip = scale_clip
        self._last_scale = 1.0

    def estimate(
        self,
        pts3d_prev: np.ndarray,
        pts3d_curr: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
    ) -> float:
        """
        Estimate scale by comparing median depths of two triangulations.

        Args:
            pts3d_prev: 3D points from previous frame pair (N, 3).
            pts3d_curr: 3D points from current frame pair (M, 3).
            R: Relative rotation from previous to current frame.
            t: Unit-normalised translation (will be scaled).

        Returns:
            scale: float — multiply t by this to get metric-consistent translation.
        """
        if (pts3d_prev is None or pts3d_curr is None
                or len(pts3d_prev) < self.min_points
                or len(pts3d_curr) < self.min_points):
            return self._last_scale

        # Depth of previous points in their own camera frame (z coordinate)
        depth_prev = self._positive_depths(pts3d_prev)

        # Transform current points into the previous camera frame and get depths
        R = np.array(R, dtype=np.float64)
        t = np.array(t, dtype=np.float64).ravel()
        pts_transformed = (R @ pts3d_curr.T).T + t
        depth_curr = self._positive_depths(pts_transformed)

        if len(depth_prev) < self.min_points or len(depth_curr) < self.min_points:
            return self._last_scale

        # Scale = ratio of median depths
        scale = np.median(depth_prev) / (np.median(depth_curr) + 1e-8)

        # Clip to avoid exploding scale on degenerate frames
        scale = float(np.clip(scale, 1.0 / self.scale_clip, self.scale_clip))

        # Smooth with previous estimate (exponential moving average)
        scale = 0.7 * self._last_scale + 0.3 * scale
        self._last_scale = scale

        return scale

    @staticmethod
    def _positive_depths(pts: np.ndarray) -> np.ndarray:
        """Return z-coordinates of points with positive depth."""
        depths = pts[:, 2]
        return depths[depths > 0.01]

    def reset(self):
        self._last_scale = 1.0
