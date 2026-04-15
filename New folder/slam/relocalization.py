# relocalization.py - Lost tracking recovery
#
# When the SLAM system loses tracking (too few matches, pose estimation fails),
# it enters a LOST state. Relocalization attempts to recover by matching the
# current frame against a database of stored keyframes using:
#
#   1. Fast retrieval: cosine similarity on mean ORB descriptor vectors.
#   2. Geometric verification: PnP (Perspective-n-Point) with RANSAC.
#      PnP solves for the absolute camera pose given 2D-3D correspondences,
#      which is more robust than Essential Matrix for relocalization because
#      it uses the known 3D map points.
#
# State machine:
#   TRACKING → LOST (when consecutive failures exceed threshold)
#   LOST → TRACKING (when relocalization succeeds)

import cv2
import numpy as np
from enum import Enum
from pose_estimation import build_intrinsic_matrix


class TrackingState(Enum):
    TRACKING = "TRACKING"
    LOST     = "LOST"


class RelocFrame:
    """A stored frame for relocalization lookup."""

    def __init__(self, frame_idx, keypoints, descriptors, points_3d, R, t):
        self.frame_idx = frame_idx
        self.keypoints = keypoints
        self.descriptors = descriptors.astype(np.uint8)
        self.points_3d = points_3d          # (N, 3) — 3D map points
        self.R = R
        self.t = t
        self._mean = descriptors.astype(np.float32).mean(axis=0)


class Relocalizer:
    """
    Detects tracking loss and attempts to recover camera pose.

    Usage in main loop:
        state = relocalizer.update_state(pose_ok)
        if state == TrackingState.LOST:
            R, t, ok = relocalizer.relocalize(curr_kp, curr_desc)
    """

    def __init__(
        self,
        lost_threshold: int = 5,       # consecutive failures before LOST
        min_pnp_inliers: int = 12,     # minimum PnP inliers to accept pose
        sim_threshold: float = 0.70,   # cosine similarity for candidate retrieval
    ):
        self.lost_threshold = lost_threshold
        self.min_pnp_inliers = min_pnp_inliers
        self.sim_threshold = sim_threshold

        self.state = TrackingState.TRACKING
        self._fail_count = 0
        self._db: list[RelocFrame] = []

        self.K = build_intrinsic_matrix()
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    # ── State management ──────────────────────────────────────────────────────

    def update_state(self, pose_ok: bool) -> TrackingState:
        """
        Call every frame with whether pose estimation succeeded.
        Returns the current tracking state.
        """
        if pose_ok:
            self._fail_count = 0
            self.state = TrackingState.TRACKING
        else:
            self._fail_count += 1
            if self._fail_count >= self.lost_threshold:
                if self.state != TrackingState.LOST:
                    print("[Relocalizer] Tracking LOST — attempting relocalization.")
                self.state = TrackingState.LOST

        return self.state

    def is_lost(self) -> bool:
        return self.state == TrackingState.LOST

    # ── Database management ───────────────────────────────────────────────────

    def add_frame(self, frame_idx, keypoints, descriptors, points_3d, R, t):
        """
        Add a frame to the relocalization database.
        Only frames with associated 3D points are useful for PnP.
        """
        if descriptors is None or points_3d is None or len(points_3d) < 4:
            return
        self._db.append(
            RelocFrame(frame_idx, keypoints, descriptors, points_3d, R, t)
        )

    # ── Relocalization ────────────────────────────────────────────────────────

    def relocalize(self, keypoints, descriptors):
        """
        Attempt to recover camera pose from the current frame.

        Returns:
            R (3,3), t (3,1), success (bool)
        """
        if descriptors is None or len(self._db) == 0:
            return None, None, False

        # Step 1: fast candidate retrieval by descriptor similarity
        curr_mean = descriptors.astype(np.float32).mean(axis=0)
        candidates = self._get_candidates(curr_mean, top_k=5)

        # Step 2: geometric verification via PnP for each candidate
        for cand in candidates:
            R, t, ok = self._pnp_verify(keypoints, descriptors, cand)
            if ok:
                self.state = TrackingState.TRACKING
                self._fail_count = 0
                print(f"[Relocalizer] Relocalized against frame {cand.frame_idx}.")
                return R, t, True

        return None, None, False

    def _get_candidates(self, curr_mean, top_k=5):
        """Return top-k database frames by cosine similarity."""
        sims = []
        for rf in self._db:
            d = np.linalg.norm(curr_mean) * np.linalg.norm(rf._mean)
            sim = float(np.dot(curr_mean, rf._mean) / d) if d > 1e-8 else 0.0
            sims.append((sim, rf))
        sims.sort(key=lambda x: -x[0])
        return [rf for sim, rf in sims[:top_k] if sim >= self.sim_threshold]

    def _pnp_verify(self, kp_curr, desc_curr, cand: RelocFrame):
        """
        Match current frame against candidate and solve PnP.

        PnP (solvePnPRansac) finds the camera pose given:
        - 2D keypoint observations in the current frame
        - Corresponding 3D map points from the candidate frame

        Returns (R, t, success).
        """
        raw = self.matcher.knnMatch(desc_curr, cand.descriptors, k=2)
        good = [m for m, n in raw
                if len([m, n]) == 2 and m.distance < 0.75 * n.distance]

        if len(good) < self.min_pnp_inliers:
            return None, None, False

        # Build 2D-3D correspondences
        # Only use matches where the train keypoint has an associated 3D point
        pts_2d, pts_3d = [], []
        for m in good:
            if m.trainIdx < len(cand.points_3d):
                pts_2d.append(kp_curr[m.queryIdx].pt)
                pts_3d.append(cand.points_3d[m.trainIdx])

        if len(pts_3d) < self.min_pnp_inliers:
            return None, None, False

        pts_2d = np.array(pts_2d, dtype=np.float64)
        pts_3d = np.array(pts_3d, dtype=np.float64)

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts_3d, pts_2d, self.K, None,
            iterationsCount=200,
            reprojectionError=4.0,
            confidence=0.99,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not ok or inliers is None or len(inliers) < self.min_pnp_inliers:
            return None, None, False

        R, _ = cv2.Rodrigues(rvec)
        return R, tvec.reshape(3, 1), True
