# map_manager.py - Sparse 3D map of triangulated world points

import numpy as np
from config import PIPELINE_PARAMS


class MapManager:
    """
    Maintains the sparse 3D map.

    Key improvements:
    - Capped at MAX_MAP_POINTS to prevent unbounded memory growth.
      When the cap is reached, oldest points are dropped (sliding window).
    - NaN / Inf guard on insertion.
    - get_point_cloud() returns a copy so callers can't mutate internal state.
    - prune_outliers() uses IQR-based filtering (more robust than percentile
      on skewed distributions produced by noisy triangulation).
    """

    def __init__(self):
        self._points: list[np.ndarray] = []   # each entry is shape (3,)
        self.max_points = PIPELINE_PARAMS["max_map_points"]
        self.total_added = 0

    def add_points(self, new_points: np.ndarray):
        """
        Add an (N, 3) array of 3D points to the map.
        Silently drops NaN / Inf values.
        """
        if new_points is None or len(new_points) == 0:
            return

        for pt in new_points:
            if np.isfinite(pt).all():
                self._points.append(pt.copy())
                self.total_added += 1

        # Enforce cap — drop oldest points
        if len(self._points) > self.max_points:
            self._points = self._points[-self.max_points:]

    def get_point_cloud(self) -> np.ndarray:
        """Return all map points as (N, 3) array."""
        if not self._points:
            return np.empty((0, 3))
        return np.array(self._points)

    def size(self) -> int:
        return len(self._points)

    def prune_outliers(self):
        """
        Remove statistical outliers using IQR on distance from centroid.
        Safe to call on small maps (< 10 points) — does nothing.
        """
        if len(self._points) < 10:
            return

        cloud = self.get_point_cloud()
        centroid = cloud.mean(axis=0)
        dists = np.linalg.norm(cloud - centroid, axis=1)

        q1, q3 = np.percentile(dists, [25, 75])
        iqr = q3 - q1
        upper = q3 + 3.0 * iqr   # 3× IQR is a conservative outlier fence

        before = len(self._points)
        self._points = [p for p, d in zip(self._points, dists) if d <= upper]
        removed = before - len(self._points)
        if removed > 0:
            print(f"[MapManager] Pruned {removed} outlier points.")
