# main.py - Monocular Visual SLAM — full pipeline

import cv2
import numpy as np
import argparse
import sys
import time
import os

from feature_extraction import FeatureExtractor
from feature_matching import FeatureMatcher
from pose_estimation import PoseEstimator
from triangulation import Triangulator
from map_manager import MapManager
from loop_closure import LoopClosureDetector
from trajectory import Trajectory
from visualization import Visualizer
from keyframe_manager import KeyframeManager
from scale_estimator import ScaleEstimator
from relocalization import Relocalizer, TrackingState
from bundle_adjustment import BundleAdjuster
from kitti_loader import KITTILoader, load_kitti_calib
from config import PIPELINE_PARAMS, CAMERA_PARAMS


# ── CLI ───────────────────────────────────────────────────────────────────────

def pick_video_file():
    """Open a file picker dialog and return the selected path."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()  # hide the empty Tk window
        path = filedialog.askopenfilename(
            title="Select a video file",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv"),
                ("All files", "*.*"),
            ]
        )
        root.destroy()
        return path if path else None
    except Exception as e:
        print(f"[WARN] File picker unavailable: {e}")
        return None


def parse_args():
    p = argparse.ArgumentParser(description="Monocular Visual SLAM")
    p.add_argument("--source", type=str, default=None,
                   help="Video file path, webcam index, or omit to open file picker")
    p.add_argument("--scale",  type=float,
                   default=PIPELINE_PARAMS["frame_resize_scale"])
    p.add_argument("--no-viz", action="store_true")
    p.add_argument("--width",  type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--no-ba",  action="store_true",
                   help="Disable bundle adjustment (faster but less accurate)")
    return p.parse_args()


def open_source(source, width=None, height=None):
    """
    Open a video source. Handles:
    - Integer / string digit  → webcam index
    - Folder with image_0/    → KITTI sequence (returns KITTILoader)
    - File path               → video file via cv2.VideoCapture
    """
    # KITTI sequence folder detection
    if os.path.isdir(source) and os.path.isdir(os.path.join(source, "image_0")):
        loader = KITTILoader(source, camera="image_0")
        if not loader.isOpened():
            print(f"[ERROR] No images found in {source}/image_0")
            sys.exit(1)
        # Auto-load calibration from calib.txt
        try:
            calib = load_kitti_calib(source)
            import config
            config.CAMERA_PARAMS.update(calib)
            print(f"[SLAM] KITTI calib loaded: fx={calib['fx']:.2f} "
                  f"cx={calib['cx']:.2f} cy={calib['cy']:.2f}")
        except Exception as e:
            print(f"[WARN] Could not load calib.txt: {e}")
        return loader

    # Webcam
    try:
        idx = int(source)
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if width:  cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        if height: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open webcam {idx}")
            sys.exit(1)
        return cap
    except ValueError:
        pass

    # Video file
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {source}")
        sys.exit(1)
    return cap


def preprocess(frame, scale):
    if scale != 1.0:
        frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale,
                           interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(frame, (3, 3), 0)


def scale_intrinsics(scale):
    if scale == 1.0:
        return
    import config
    for k in ("fx", "fy", "cx", "cy"):
        config.CAMERA_PARAMS[k] *= scale


# ── HUD helper ────────────────────────────────────────────────────────────────

def show_hud(frame, viz, stats):
    img = viz.draw_hud(frame, stats) if viz else frame
    cv2.imshow("SLAM (q=quit)", img)
    cv2.waitKey(1)


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run(args):
    # If no source given, open file picker
    if args.source is None:
        picked = pick_video_file()
        if picked:
            args.source = picked
            print(f"[SLAM] Selected: {picked}")
        else:
            args.source = "0"   # fall back to webcam
            print("[SLAM] No file selected, using webcam (index 0).")

    scale_intrinsics(args.scale)
    cap = open_source(args.source, args.width, args.height)

    # Modules
    extractor  = FeatureExtractor()
    matcher    = FeatureMatcher()
    estimator  = PoseEstimator()
    tri        = Triangulator()
    map_mgr    = MapManager()
    loop_det   = LoopClosureDetector()
    trajectory = Trajectory()
    kf_mgr     = KeyframeManager()
    scale_est  = ScaleEstimator()
    reloc      = Relocalizer()
    ba         = BundleAdjuster() if not args.no_ba else None
    viz        = Visualizer() if not args.no_viz else None

    cfg         = PIPELINE_PARAMS
    MIN_FEAT    = cfg["min_features"]
    MIN_MATCH   = cfg["min_matches"]
    MIN_INLIERS = cfg["min_inliers"]
    VIZ_EVERY   = cfg["viz_every"]
    PRUNE_EVERY = cfg["prune_every"]
    LOOP_EVERY  = cfg["loop_check_every"]
    BA_EVERY    = 20   # run local BA every N keyframes

    lc_frames   = []
    prev_pts3d  = None   # 3D points from previous frame pair (for scale)
    frame_idx   = 0
    fps         = 0.0
    kf_since_ba = 0

    # ── Bootstrap ─────────────────────────────────────────────────────────
    prev_frame = prev_kp = prev_desc = None
    print("[SLAM] Waiting for first usable frame...")
    while prev_frame is None:
        ret, raw = cap.read()
        if not ret:
            print("[ERROR] Cannot read source."); sys.exit(1)
        frame = preprocess(raw, args.scale)
        kp, desc = extractor.extract(frame)
        if desc is not None and len(kp) >= MIN_FEAT:
            prev_frame, prev_kp, prev_desc = frame, kp, desc
            print(f"[SLAM] Bootstrap OK — {len(kp)} features.")

    print("[SLAM] Running. Press 'q' to quit.")

    # ── Main loop ──────────────────────────────────────────────────────────
    while True:
        ret, raw = cap.read()
        if not ret:
            print("[SLAM] Stream ended."); break

        t0 = time.time()
        frame = preprocess(raw, args.scale)
        frame_idx += 1

        # 1. Feature extraction
        curr_kp, curr_desc = extractor.extract(frame)
        n_feat = len(curr_kp) if curr_kp else 0
        stats  = dict(frame_idx=frame_idx, fps=fps, features=n_feat,
                      matches=0, inliers=0, map_pts=map_mgr.size())

        if curr_desc is None or n_feat < MIN_FEAT:
            print(f"[{frame_idx:04d}] SKIP feat={n_feat}")
            reloc.update_state(False)
            show_hud(frame, viz, stats)
            continue

        # ── Relocalization path ────────────────────────────────────────────
        if reloc.is_lost():
            R_rel, t_rel, ok = reloc.relocalize(curr_kp, curr_desc)
            if ok:
                trajectory.update(R_rel, t_rel)
                prev_frame, prev_kp, prev_desc = frame, curr_kp, curr_desc
                print(f"[{frame_idx:04d}] Relocalized!")
            else:
                print(f"[{frame_idx:04d}] Still LOST...")
                show_hud(frame, viz, stats)
                continue

        # 2. Feature matching
        matches = matcher.match(prev_desc, curr_desc)
        n_match = len(matches)
        stats["matches"] = n_match

        if n_match < MIN_MATCH:
            print(f"[{frame_idx:04d}] SKIP match={n_match}")
            reloc.update_state(False)
            show_hud(frame, viz, stats)
            continue

        pts_prev, pts_curr = matcher.get_matched_points(prev_kp, curr_kp, matches)

        # 3. Pose estimation
        R, t, inlier_mask, ok = estimator.estimate(pts_prev, pts_curr)
        n_inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
        stats["inliers"] = n_inliers

        tracking_ok = ok and n_inliers >= MIN_INLIERS
        reloc.update_state(tracking_ok)

        if not tracking_ok:
            print(f"[{frame_idx:04d}] SKIP inliers={n_inliers}")
            show_hud(frame, viz, stats)
            continue

        pts_prev_in, pts_curr_in = estimator.filter_inliers(
            pts_prev, pts_curr, inlier_mask
        )

        # 4. Scale recovery — correct the unit-normalised translation
        scale = scale_est.estimate(prev_pts3d, None, R, t)
        t_scaled = t * scale

        # 5. Trajectory update
        trajectory.update(R, t_scaled)
        R_world, t_world = trajectory.get_latest_Rt()

        # 6. Triangulation
        new_pts = tri.triangulate(
            R_world, t_world,
            np.eye(3), np.zeros((3, 1)),
            pts_prev_in, pts_curr_in,
        )
        map_mgr.add_points(new_pts)
        prev_pts3d = new_pts if len(new_pts) > 0 else prev_pts3d
        stats["map_pts"] = map_mgr.size()

        # 7. Keyframe management
        if kf_mgr.should_insert(frame_idx, R, t_scaled, n_match, len(prev_kp)):
            kf = kf_mgr.insert(frame_idx, R_world, t_world,
                               curr_kp, curr_desc, new_pts)
            reloc.add_frame(frame_idx, curr_kp, curr_desc, new_pts,
                            R_world, t_world)
            kf_since_ba += 1

            # 8. Local Bundle Adjustment (every BA_EVERY keyframes)
            if ba and kf_since_ba >= BA_EVERY and kf_mgr.size() >= 3:
                observations, win_pts = kf_mgr.build_observations()
                if len(observations) >= 8 and len(win_pts) >= 4:
                    opt_poses, opt_pts = ba.adjust(
                        kf_mgr.get_window_poses(), win_pts, observations
                    )
                    kf_mgr.update_poses_from_ba(opt_poses)
                kf_since_ba = 0

        # 9. Loop closure
        loop_det.register_keyframe(
            frame_idx, trajectory.length() - 1, curr_kp, curr_desc
        )
        if frame_idx % LOOP_EVERY == 0:
            found, kf, _, _ = loop_det.detect(frame_idx, curr_kp, curr_desc)
            if found and kf is not None:
                lc_frames.append(trajectory.length() - 1)
                correction = loop_det.compute_correction(
                    trajectory.get_latest_pose(),
                    trajectory.poses[kf.pose_idx],
                )
                # Smooth correction — no sudden jump
                loop_det.apply_smooth_correction(
                    trajectory.poses, kf.pose_idx + 1, correction
                )
                print(f"[{frame_idx:04d}] Loop closure applied (smooth).")

        # 10. Map pruning
        if frame_idx % PRUNE_EVERY == 0:
            map_mgr.prune_outliers()

        # 11. FPS
        fps = 0.9 * fps + 0.1 / max(time.time() - t0, 1e-6)
        stats["fps"] = fps

        # 12. Visualisation
        match_img = matcher.draw_matches(prev_frame, prev_kp, frame, curr_kp, matches)
        if viz:
            match_img = viz.draw_hud(match_img, stats)
        cv2.imshow("SLAM (q=quit)", match_img)

        if viz and frame_idx % VIZ_EVERY == 0:
            ba_window_poses = kf_mgr.get_window_poses() if kf_mgr.size() > 0 else []
            stats["ba_window"] = len(ba_window_poses)
            viz.update(trajectory.get_positions(),
                       map_mgr.get_point_cloud(), lc_frames, ba_window_poses)

        print(
            f"[{frame_idx:04d}] fps={fps:.1f} feat={n_feat} "
            f"match={n_match} inlier={n_inliers} scale={scale:.3f} "
            f"new3d={len(new_pts)} map={map_mgr.size()} "
            f"kfs={kf_mgr.size()} state={reloc.state.value}"
        )

        prev_frame, prev_kp, prev_desc = frame, curr_kp, curr_desc

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[SLAM] User quit."); break

    # ── Cleanup ────────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    if viz:
        viz.close()
    print(f"\n[SLAM] Done. frames={frame_idx} map={map_mgr.size()} "
          f"total_added={map_mgr.total_added}")


if __name__ == "__main__":
    run(parse_args())
