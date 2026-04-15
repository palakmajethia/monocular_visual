# keyframe_manager.py - Keyframe selection with baseline and overlap checks
#
# Not every frame should be used for triangulation and BA.
# A good keyframe must have:
#   1. Sufficient translation baseline from the last keyframe
#      (too little baseline → degenerate triangulation, near-zero depth variance)
#   2. Sufficient feature overlap with the last keyframe
#      (too little overlap → tracking lost)
#   3. Minimum time gap (avoid redundant keyframes on slow motion)
#
# This module decides WHEN to insert a new keyframe and maintains a
# sliding window of recent keyframes for local Bundle Adjustment.

import numpy as np


class Keyframe:
    """One keyframe entry in the sliding window."""

    _counter = 0

    def __init__(self, frame_idx: int, R: np.ndarray, t: np.ndarray,
                 keypoints, descriptors, points_3d: np.ndarray):
        self.id = Keyframe._counter
        Keyframe._counter += 1
        self.frame_idx = frame_idx
        self.R = R.copy()
        self.t = t.copy().reshape(3, 1)
        self.keypoints = keypoints
        self.descriptors = descriptors
        self.points_3d = points_3d.copy() if points_3d is not None else np.empty((0, 3))
        # Observations: list of (pt_idx_in_window, u, v)
        self.observations: list[tuple] = []


class KeyframeManager:
    """
    Decides when to insert keyframes and maintains a sliding window
    of recent keyframes for local Bundle Adjustment.

    Selection criteria (all must pass):
    - At least `min_frames` frames since last keyframe.
    - Translation baseline >= `min_baseline` (relative to scene scale proxy).
    - Feature overlap with last keyframe <= `max_overlap` ratio
      (if overlap is too high, the view hasn't changed enough).

    Sliding window:
    - Keeps the last `window_size` keyframes.
    - Older keyframes are marginalised (dropped) but their 3D points
      are kept in the global map.
    """

    def __init__(
        self,
        min_frames: int = 5,
        min_baseline: float = 0.02,   # fraction of median scene depth
        max_overlap: float = 0.90,    # max ratio of shared features
        window_size: int = 7,
    ):
        self.min_frames = min_frames
        self.min_baseline = min_baseline
        self.max_overlap = max_overlap
        self.window_size = window_size

        self.keyframes: list[Keyframe] = []
        self._last_kf_frame_idx = -min_frames

    # ── Public API ────────────────────────────────────────────────────────────

    def should_insert(
        self,
        frame_idx: int,
        R: np.ndarray,
        t: np.ndarray,
        n_matches: int,
        n_prev_features: int,
    ) -> bool:
        """
        Decide whether the current frame qualifies as a new keyframe.

        Args:
            frame_idx: Current frame counter.
            R, t: Current camera pose relative to last keyframe.
            n_matches: Number of feature matches with last keyframe.
            n_prev_features: Feature count of last keyframe.

        Returns:
            True if a new keyframe should be inserted.
        """
        # Always insert the very first keyframe
        if not self.keyframes:
            return True

        # Minimum frame gap
        if frame_idx - self._last_kf_frame_idx < self.min_frames:
            return False

        # Baseline check: translation magnitude
        baseline = np.linalg.norm(t)
        if baseline < self.min_baseline:
            return False

        # Overlap check: if too many features are still shared, skip
        overlap = n_matches / max(n_prev_features, 1)
        if overlap > self.max_overlap:
            return False

        return True

    def insert(
        self,
        frame_idx: int,
        R: np.ndarray,
        t: np.ndarray,
        keypoints,
        descriptors,
        points_3d: np.ndarray,
    ) -> Keyframe:
        """Insert a new keyframe and maintain the sliding window."""
        kf = Keyframe(frame_idx, R, t, keypoints, descriptors, points_3d)
        self.keyframes.append(kf)
        self._last_kf_frame_idx = frame_idx

        # Marginalise oldest keyframe if window is full
        if len(self.keyframes) > self.window_size:
            self.keyframes.pop(0)

        return kf

    def get_window_poses(self):
        """Return list of (R, t) for all keyframes in the window."""
        return [(kf.R, kf.t) for kf in self.keyframes]

    def get_window_points(self) -> np.ndarray:
        """Return all 3D points from keyframes in the window."""
        all_pts = [kf.points_3d for kf in self.keyframes
                   if len(kf.points_3d) > 0]
        if not all_pts:
            return np.empty((0, 3))
        return np.vstack(all_pts)

    def build_observations(self):
        """
        Build observation list for Bundle Adjustment.

        Returns:
            observations: list of (cam_idx, pt_idx, u, v)
            points_3d: np.ndarray (N, 3) — all points in window
        """
        observations = []
        all_pts = []
        pt_offset = 0

        for cam_idx, kf in enumerate(self.keyframes):
            for i, pt in enumerate(kf.points_3d):
                all_pts.append(pt)
                # Use the keypoint that produced this point as the observation
                if i < len(kf.keypoints):
                    u, v = kf.keypoints[i].pt
                    observations.append((cam_idx, pt_offset + i, u, v))
            pt_offset += len(kf.points_3d)

        pts_array = np.array(all_pts) if all_pts else np.empty((0, 3))
        return observations, pts_array

    def update_poses_from_ba(self, optimised_poses):
        """Write BA-optimised poses back into the keyframe window."""
        for kf, (R, t) in zip(self.keyframes, optimised_poses):
            kf.R = R
            kf.t = t.reshape(3, 1)

    def size(self) -> int:
        return len(self.keyframes)

    def last_keyframe(self):
        return self.keyframes[-1] if self.keyframes else None
