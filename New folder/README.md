# Monocular Visual SLAM

A complete, modular Python implementation of a real-time monocular visual SLAM pipeline.

## Features

- ORB feature detection with CLAHE contrast enhancement
- BFMatcher + Lowe ratio test + deduplication
- Essential matrix estimation via RANSAC
- Relative scale recovery (median depth consistency)
- Keyframe-based map management with sliding window
- Local Bundle Adjustment (scipy least squares, sparse Jacobian)
- Loop closure detection with smooth pose graph correction
- Lost tracking detection + PnP-based relocalization
- Camera calibration tool (checkerboard)
- Live HUD: FPS, features, matches, inliers, map points
- 2D trajectory + 3D point cloud visualization

## Project Structure

```
slam/
├── config.py               # All tunable parameters
├── feature_extraction.py   # ORB + CLAHE
├── feature_matching.py     # BFMatcher + ratio test
├── pose_estimation.py      # Essential matrix → R, t
├── triangulation.py        # DLT triangulation
├── map_manager.py          # Sparse map + pruning
├── trajectory.py           # Incremental pose accumulation
├── keyframe_manager.py     # Keyframe selection + sliding window
├── scale_estimator.py      # Monocular scale recovery
├── bundle_adjustment.py    # Local BA (scipy, sparse Jacobian)
├── loop_closure.py         # Loop detection + smooth correction
├── relocalization.py       # Lost tracking recovery (PnP)
├── visualization.py        # Matplotlib + OpenCV HUD
├── calibration.py          # Camera calibration tool
└── main.py                 # Pipeline orchestration
```

## Setup

```bash
pip install -r requirements.txt
```

## Camera Calibration (do this first)

Print a checkerboard, then:

```bash
# Live webcam calibration (capture 20 frames)
python slam/calibration.py --source 0 --rows 9 --cols 6

# From saved images
python slam/calibration.py --images "calib_imgs/*.jpg" --rows 9 --cols 6
```

Paste the printed `CAMERA_PARAMS` values into `slam/config.py`.

## Running

```bash
# Webcam (default scale=0.5 from config)
python slam/main.py --source 0

# Video file
python slam/main.py --source path/to/video.mp4

# Full resolution, no BA (faster)
python slam/main.py --source 0 --scale 1.0 --no-ba

# Headless
python slam/main.py --source 0 --no-viz
```

## Webcam Intrinsics (quick estimate)

If you skip calibration, set these in `config.py` for a 640×480 webcam at scale=0.5:

```python
CAMERA_PARAMS = {
    "fx": 320.0, "fy": 320.0,
    "cx": 160.0, "cy": 120.0,
}
```

## Requirements

```
opencv-python >= 4.8
numpy >= 1.24
matplotlib >= 3.7
scipy >= 1.10
```
