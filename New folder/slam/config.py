# config.py - Central configuration for the SLAM pipeline
# Tune these values to match your camera and environment.

# ── Camera intrinsics ─────────────────────────────────────────────────────────
# For webcam: estimate fx ≈ fy ≈ image_width (rough approximation).
# For KITTI sequence 00, use the values below.
CAMERA_PARAMS = {
    "fx": 718.856,
    "fy": 718.856,
    "cx": 607.1928,
    "cy": 185.2157,
}

# ── ORB feature detector ──────────────────────────────────────────────────────
ORB_PARAMS = {
    "nfeatures": 3000,       # more features → better matching on texture-poor scenes
    "scaleFactor": 1.2,      # pyramid scale between levels
    "nlevels": 8,            # number of pyramid levels
    "edgeThreshold": 19,     # border margin (smaller = more edge features)
    "fastThreshold": 10,     # lower = detect weaker corners (helps on low-texture)
    "scoreType": 0,          # 0 = HARRIS_SCORE (more stable), 1 = FAST_SCORE
    "patchSize": 31,
    "WTA_K": 2,
}

# ── Feature matching ──────────────────────────────────────────────────────────
MATCHING_PARAMS = {
    "ratio_threshold": 0.72,  # Lowe ratio — lower = stricter, fewer but better matches
}

# ── RANSAC for Essential Matrix ───────────────────────────────────────────────
RANSAC_PARAMS = {
    "prob": 0.999,
    "threshold": 1.0,         # reprojection error in pixels
    "min_inliers": 15,        # reject pose if fewer inliers than this
}

# ── Triangulation depth filter ────────────────────────────────────────────────
TRIANGULATION_PARAMS = {
    "min_depth": 0.05,
    "max_depth": 200.0,
}

# ── Loop closure ──────────────────────────────────────────────────────────────
LOOP_CLOSURE_PARAMS = {
    "min_keyframe_interval": 15,   # minimum frames between stored keyframes
    "similarity_threshold": 0.80,  # cosine similarity to trigger candidate check
    "min_matches": 40,             # geometric verification match count
    "min_skip_frames": 40,         # ignore keyframes within this many frames
}

# ── Pipeline thresholds ───────────────────────────────────────────────────────
PIPELINE_PARAMS = {
    "min_features": 200,      # skip frame if fewer features detected
    "min_matches": 30,        # skip frame if fewer matches found
    "min_inliers": 15,        # skip frame if fewer RANSAC inliers
    "frame_resize_scale": 0.5,  # resize input for speed (1.0 = no resize)
    "viz_every": 3,           # refresh matplotlib every N frames
    "prune_every": 60,        # prune map outliers every N frames
    "loop_check_every": 10,   # check loop closure every N frames
    "max_map_points": 50000,  # cap map size to avoid memory growth
}
