"""
Road Health Monitoring - Full pipeline (any image size, single image or folder)

Image -> (undistort) -> YOLO segmentation -> Depth Anything V2 (metric)
      -> global road plane + scale from camera height -> reject off-road detections
      -> per-pothole local road plane -> pothole geometry -> confidence flags

Usage:
  python pipeline.py --image road.jpg --camera_height 1.20
  python pipeline.py --image test_images/ --camera_height 1.20 --depth_model base

INTRINSICS (how the camera matrix is chosen for each image):
  * 4:3 landscape or 3:4 portrait image -> assumed to come from the calibrated
    phone; K is scaled to the image size and the image is undistorted.
  * any other shape, or --uncalibrated  -> approximate K from an assumed field
    of view, NO undistortion, results flagged "approximate" and confidence LOW.
  Use --uncalibrated for any 4:3 image that did NOT come from your calibrated phone.

DEPTH + SCALE:
  Depth Anything V2 (outdoor metric) gives metric depth with no unknown shift, but
  its absolute scale is tuned to a car-mounted camera, so it is rescaled so the
  road plane (fitted on the bottom of the image) lies exactly camera_height below
  the camera. Photograph the road with the lower part of the frame on road surface.
  Validate against physically measured potholes before trusting centimetres.
"""

import os
import glob
import json
import argparse
import traceback
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")             # save figures to file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch
import open3d as o3d
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_PATH = "pot2.jpeg"          # a file OR a folder of images
YOLO_MODEL_PATH = str(Path(__file__).resolve().parent.parent / "best.pt")
OUTPUT_DIR = "output"

# Height of the camera optical centre above the road, in metres. MEASURE IT.
CAMERA_HEIGHT_M = 1.20

# Calibration (chessboard run, CALIB_FIX_K3 + zero tangential distortion)
CALIB_W, CALIB_H = 4000, 3000
K_CALIB = np.array([[2.93458303e+03, 0.0, 2.03883972e+03],
                    [0.0, 2.93947398e+03, 1.53518714e+03],
                    [0.0, 0.0, 1.0]], dtype=np.float64)
DIST = np.array([0.10103511, -0.20863587, 0.0, 0.0, 0.0], dtype=np.float64)
CALIB_RMS_PX = 0.498

# Field of view (long image side) used when the image is NOT from the calibrated
# camera. Default = the calibrated phone's FOV, derived from its focal length.
DEFAULT_HFOV_DEG = float(np.degrees(2 * np.arctan((CALIB_W / 2) / K_CALIB[0, 0])))

DEPTH_MODEL_IDS = {
    "small": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
}

YOLO_CONF = 0.25
MASK_DUPLICATE_OVERLAP = 0.5      # fraction of a mask covered by a stronger one
RING_MAX_POINTS = 200_000
MAX_SCENE_DEPTH_M = 15.0

# Global road plane: fitted on the bottom part of the image (assumed road).
ROAD_SEED_FRACTION = 0.35
ROAD_FIT_REL_THRESHOLD = 0.01     # RANSAC threshold as a fraction of median distance
MIN_ROAD_INLIER_RATIO = 0.5

# A detection must lie on the road surface: not far above it (walls, vehicles).
# Tolerances grow with distance because monocular depth error does.
ON_ROAD_MAX_HEIGHT_M = 0.10
ON_ROAD_REL_TOL = 0.02
MIN_ON_ROAD_FRACTION = 0.6
ROAD_BAND_M = 0.03                # |height| band used to pick road pixels for local planes
ROAD_BAND_REL = 0.01

# Local plane around each pothole
LOCAL_PLANE_MIN_THR_M = 0.005
LOCAL_PLANE_REL_THR = 0.004
MAX_LOCAL_TILT_DEG = 15.0         # larger tilt vs the global road -> use global normal
EDGE_ERODE_FRAC = 0.08            # mask-edge pixels mix road and pothole depth
DEPTH_PERCENTILE = 90

MAX_PLAUSIBLE_DEPTH_M = 0.30
MAX_RELIABLE_DISTANCE_M = 6.0
SCALE_VALIDATED = False           # set True only after validating vs ground truth
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

rng = np.random.default_rng(0)


def size_thresholds(h, w):
    """Pixel-count thresholds that scale with image resolution."""
    px = h * w
    return {
        "min_mask": max(50, int(4e-5 * px)),
        "road_seed_min": max(500, int(2e-3 * px)),
        "ring_local_min": max(100, int(4e-5 * px)),
        "scene_stride": max(1, int(round(max(h, w) / 500))),
    }


# ============================================================
# 1. IMAGE LOADING + INTRINSICS + UNDISTORTION
# ============================================================

def load_and_prepare(path, force_uncalibrated=False, hfov_deg=None):
    # EXIF orientation applied -> the image is upright for YOLO / depth
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    h, w = img.shape[:2]
    landscape_ratio = CALIB_W / CALIB_H

    if not force_uncalibrated and abs(w / h - landscape_ratio) < 0.01:
        s = w / CALIB_W
        K = K_CALIB.copy()
        K[0, :] *= s
        K[1, :] *= s
        mode = "calibrated"
    elif not force_uncalibrated and abs(w / h - 1 / landscape_ratio) < 0.01:
        # Upright portrait photo from the same sensor (rotated 90 deg).
        # The distortion model is purely radial, so it is rotation invariant;
        # the principal point is approximated by the image centre.
        s = h / CALIB_W
        K = np.array([[K_CALIB[1, 1] * s, 0, w / 2.0],
                      [0, K_CALIB[0, 0] * s, h / 2.0],
                      [0, 0, 1.0]])
        mode = "calibrated"
    else:
        hf = np.radians(hfov_deg if hfov_deg else DEFAULT_HFOV_DEG)
        f = (max(w, h) / 2.0) / np.tan(hf / 2.0)
        K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
        mode = "approximate"

    if mode == "calibrated":
        img = cv2.undistort(img, K, DIST, None, K)
        print(f"[intrinsics] {w}x{h}: calibrated K (fx={K[0,0]:.1f}), image undistorted")
    else:
        print(f"[intrinsics] {w}x{h}: APPROXIMATE K (fx={K[0,0]:.1f}, assumed FOV "
              f"{np.degrees(2*np.arctan(max(w,h)/2/K[0,0])):.1f} deg), NOT undistorted")
    return img, K, mode


# ============================================================
# 2. MODELS (loaded once, reused for every image)
# ============================================================

def load_models(yolo_path, depth_size, device):
    print("Loading YOLO...")
    yolo = YOLO(yolo_path)
    model_id = DEPTH_MODEL_IDS[depth_size]
    print(f"Loading depth model ({model_id})...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    depth_model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
    return yolo, processor, depth_model


def run_yolo(model, img_bgr, device, min_mask, conf_threshold):
    # retina_masks -> masks at full image resolution instead of upsampled 160x160
    res = model.predict(source=img_bgr, device=device, conf=conf_threshold,
                        retina_masks=True, verbose=False)[0]
    if res.masks is None or len(res.masks) == 0:
        return []
    masks = res.masks.data.cpu().numpy() > 0.5
    confs = res.boxes.conf.cpu().numpy()
    kept = []
    for i in np.argsort(-confs):
        m = masks[i]
        area = m.sum()
        if area < min_mask:
            continue
        # box NMS lets overlapping duplicate masks through; drop them at mask level
        if any((m & k["mask"]).sum() > MASK_DUPLICATE_OVERLAP * area for k in kept):
            continue
        kept.append({"mask": m, "yolo_conf": float(confs[i])})
    return kept


def run_depth(processor, model, img_bgr, device):
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=rgb, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs)
    depth = processor.post_process_depth_estimation(out, target_sizes=[(h, w)])[0]
    return depth["predicted_depth"].cpu().numpy().astype(np.float32)


# ============================================================
# 3. GEOMETRY HELPERS
# ============================================================

def backproject(u, v, Z, K):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return np.stack([(u - cx) * Z / fx, (v - cy) * Z / fy, Z], axis=1)


def kernel(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def ring_mask(mask, union_mask):
    """Pixels around a pothole, excluding every detection mask."""
    s = np.sqrt(mask.sum())
    r_out = int(max(30, 0.6 * s))
    r_in = int(max(5, 0.1 * s))
    outer = cv2.dilate(mask.astype(np.uint8), kernel(r_out)) > 0
    inner = cv2.dilate(union_mask.astype(np.uint8), kernel(r_in)) > 0
    return outer & ~inner


def orient_plane(n, d):
    """Camera (origin) on the positive side: signed distance > 0 = above road."""
    return (-n, -d) if d < 0 else (n, d)


def fit_plane(points, threshold):
    """RANSAC plane n.x + d = 0 (|n| = 1), refined by least squares on the inliers."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    _, inliers = pcd.segment_plane(distance_threshold=threshold,
                                   ransac_n=3, num_iterations=2000)
    inliers = np.asarray(inliers)
    P = points[inliers]
    c = P.mean(axis=0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][2]
    n, d = orient_plane(n, -float(n @ c))
    return n, d, inliers


def subsample(idx_arrays, max_n):
    n = len(idx_arrays[0])
    if n <= max_n:
        return idx_arrays
    sel = rng.choice(n, max_n, replace=False)
    return tuple(a[sel] for a in idx_arrays)


def height_map(depth_m, K, n, d):
    """Signed height of every pixel's 3D point above the plane n.x + d = 0."""
    h, w = depth_m.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = ((np.arange(w, dtype=np.float32) - cx) / fx)[None, :]
    y = ((np.arange(h, dtype=np.float32) - cy) / fy)[:, None]
    return depth_m * (n[0] * x + n[1] * y + n[2]) + d


# ============================================================
# 4. GLOBAL ROAD PLANE + SCALE (known camera height)
# ============================================================

def fit_road_plane(depth_raw, K, union, camera_height, th):
    """Fit the road on the bottom of the image (detections excluded), then rescale
    depth so the camera sits camera_height above that plane."""
    h, w = depth_raw.shape
    seed = np.zeros((h, w), bool)
    seed[int(h * (1 - ROAD_SEED_FRACTION)):] = True
    seed &= ~(cv2.dilate(union.astype(np.uint8), kernel(max(5, int(0.01 * max(h, w))))) > 0)

    vs, us = np.nonzero(seed)
    if len(vs) < th["road_seed_min"]:
        raise ValueError("Too few road pixels at the bottom of the image to fit the road plane.")
    vs, us = subsample((vs, us), RING_MAX_POINTS)
    Z = depth_raw[vs, us].astype(np.float64)
    pts = backproject(us.astype(np.float64), vs.astype(np.float64), Z, K)
    n, d_raw, inl = fit_plane(pts, ROAD_FIT_REL_THRESHOLD * float(np.median(Z)))

    inlier_ratio = len(inl) / len(pts)
    scale = camera_height / d_raw
    pitch_deg = float(np.degrees(np.arcsin(np.clip(-n[2], -1, 1))))
    warnings = []
    if inlier_ratio < MIN_ROAD_INLIER_RATIO:
        warnings.append("bottom of image is not a clean plane: road scale is unreliable")
    if -n[1] < 0:
        warnings.append("road plane normal points the wrong way: image may not be upright")
    print(f"[road] raw camera-road distance {d_raw:.2f}, scale {scale:.3f}, "
          f"pitch {pitch_deg:.1f} deg, inliers {inlier_ratio:.2f}")
    return {
        "normal": n, "d_raw": float(d_raw), "scale": float(scale),
        "inlier_ratio": float(inlier_ratio), "pitch_deg": pitch_deg, "warnings": warnings,
    }


# ============================================================
# 5. MEASURE ONE POTHOLE
# ============================================================

def measure_pothole(inst, depth_m, heights, road_px, union_mask, K, n_g, idx, th, mode):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    mask, yolo_conf = inst["mask"], inst["yolo_conf"]

    ring = ring_mask(mask, union_mask) & road_px
    rv, ru = np.nonzero(ring)
    if len(rv) < th["ring_local_min"]:
        return None, "too few road pixels around the detection"
    rv, ru = subsample((rv, ru), RING_MAX_POINTS)
    road_pts = backproject(ru.astype(np.float64), rv.astype(np.float64),
                           depth_m[rv, ru].astype(np.float64), K)
    thr = max(LOCAL_PLANE_MIN_THR_M, LOCAL_PLANE_REL_THR * float(np.median(road_pts[:, 2])))
    n, d, inl = fit_plane(road_pts, thr)

    tilt = float(np.degrees(np.arccos(np.clip(abs(n @ n_g), 0, 1))))
    plane_source = "local"
    if tilt > MAX_LOCAL_TILT_DEG:
        # Local fit latched onto something other than the road: keep the global
        # road orientation and only fit its offset to the surrounding road.
        n = n_g
        d = float(np.median(-(road_pts @ n)))
        inl = np.nonzero(np.abs(road_pts @ n + d) < thr)[0]
        plane_source = "global"
    inlier_ratio = len(inl) / len(road_pts)
    plane_rms = float(np.sqrt(np.mean((road_pts[inl] @ n + d) ** 2))) if len(inl) else float("inf")

    # Depth from the mask interior only
    sq = np.sqrt(mask.sum())
    core = cv2.erode(mask.astype(np.uint8), kernel(max(2, int(EDGE_ERODE_FRAC * sq)))) > 0
    if core.sum() < 50:
        core = mask
    v, u = np.nonzero(core)
    core_pts = backproject(u.astype(np.float64), v.astype(np.float64),
                           depth_m[v, u].astype(np.float64), K)
    core_below = -(core_pts @ n + d)
    depth_val = max(0.0, float(np.percentile(core_below, DEPTH_PERCENTILE)))
    mean_depth = float(np.clip(core_below, 0, None).mean())
    distance_m = float(np.median(core_pts[:, 2]))

    # Footprint on the road plane (intersect each pixel ray with the plane)
    v, u = np.nonzero(mask)
    pts = backproject(u.astype(np.float64), v.astype(np.float64),
                      depth_m[v, u].astype(np.float64), K)
    depth_below = -(pts @ n + d)
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], axis=1)
    denom = rays @ n
    t = -d / np.where(np.abs(denom) < 1e-9, np.nan, denom)
    ok = np.isfinite(t) & (t > 0)
    if ok.sum() < 3:
        return None, "detection does not project onto the road plane"
    plane_pts = rays[ok] * t[ok, None]
    pix_area = (t[ok] ** 2) / (fx * fy) / np.maximum(np.abs(denom[ok]), 1e-3)
    area_m2 = float(pix_area.sum())
    volume_m3 = float((np.clip(depth_below[ok], 0, None) * pix_area).sum())

    # Length / width: oriented bounding rectangle in plane coordinates
    e1 = np.cross(n, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(n, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    xy = np.stack([plane_pts @ e1, plane_pts @ e2], axis=1).astype(np.float32)
    (_, _), (rw, rh), _ = cv2.minAreaRect(xy)
    length_m, width_m = float(max(rw, rh)), float(min(rw, rh))

    flags = []
    if depth_val > MAX_PLAUSIBLE_DEPTH_M:
        flags.append("implausible_depth")
    if depth_val < 3 * plane_rms:
        flags.append("depth_within_noise")
    if distance_m > MAX_RELIABLE_DISTANCE_M:
        flags.append("far_from_camera")
    if plane_source == "global":
        flags.append("local_plane_tilted")
    if mode != "calibrated":
        flags.append("approximate_intrinsics")

    # Confidence (project engineering rule, not a standard)
    score = 0
    score += 20 if yolo_conf >= 0.6 else 10 if yolo_conf >= 0.4 else 0
    score += 15 if inst["on_road_fraction"] >= 0.9 else 0
    score += 15 if inlier_ratio >= 0.6 else 0
    score += 15 if plane_rms <= 0.01 else 0
    score += 15 if depth_val >= 3 * plane_rms else 0
    score += 10 if distance_m <= 4.0 else 0
    score += 10 if (mode == "calibrated" and CALIB_RMS_PX <= 0.5) else 0
    confidence = "HIGH" if score >= 80 else "MEDIUM" if score >= 60 else "LOW"
    if "implausible_depth" in flags or mode != "calibrated":
        confidence = "LOW"
    elif not SCALE_VALIDATED and confidence == "HIGH":
        confidence = "MEDIUM"              # metric scale not validated yet

    result = {
        "pothole_id": idx,
        "yolo_confidence": round(yolo_conf, 3),
        "depth_cm": round(depth_val * 100, 2),
        "mean_depth_cm": round(mean_depth * 100, 2),
        "length_m": round(length_m, 3),
        "width_m": round(width_m, 3),
        "area_m2": round(area_m2, 4),
        "volume_m3": round(volume_m3, 5),
        "distance_m": round(distance_m, 2),
        "mask_pixels": int(mask.sum()),
        "on_road_fraction": round(inst["on_road_fraction"], 3),
        "plane_source": plane_source,
        "plane_tilt_deg": round(tilt, 1),
        "plane_inlier_ratio": round(inlier_ratio, 3),
        "plane_rms_m": round(plane_rms, 4),
        "flags": flags,
        "confidence_score": score,
        "confidence": confidence,
        "intrinsics_mode": mode,
        "scale_validated": SCALE_VALIDATED,
    }

    dnorm = np.clip(depth_below / (np.percentile(np.clip(depth_below, 0, None), 99) + 1e-9), 0, 1)
    cmap = cv2.applyColorMap((dnorm * 255).astype(np.uint8).reshape(-1, 1),
                             cv2.COLORMAP_INFERNO).reshape(-1, 3)[:, ::-1] / 255.0
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cmap)

    c = plane_pts.mean(axis=0)
    half = max(length_m, width_m, 0.5)
    quad = np.array([c + half * (a * e1 + b * e2)
                     for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(quad)
    mesh.triangles = o3d.utility.Vector3iVector([[0, 1, 2], [0, 2, 3], [2, 1, 0], [3, 2, 0]])
    mesh.paint_uniform_color([0.3, 0.6, 1.0])
    return (result, pcd, mesh, (v, u, np.clip(depth_below, 0, None))), None


# ============================================================
# 6. PROCESS ONE IMAGE
# ============================================================

def draw_overlay(img_bgr, labelled):
    ov = img_bgr.copy()
    h, w = ov.shape[:2]
    fs = max(0.5, max(h, w) / 1600)
    for mask, color, text in labelled:
        ov[mask] = (0.55 * ov[mask] + 0.45 * np.array(color)).astype(np.uint8)
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnts, -1, color, max(1, int(2 * fs)))
        ys, xs = np.nonzero(mask)
        org = (int(xs.min()), max(int(ys.min()) - 6, int(20 * fs)))
        cv2.putText(ov, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), int(4 * fs) + 1)
        cv2.putText(ov, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, color, max(1, int(2 * fs)))
    return ov


def save_summary(path, img_bgr, mask_overlay, depth_m, heights, pothole_depth_m,
                 accepted_union, depth_overlay, max_d):
    rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    panels = [
        (rgb(img_bgr), "Original road image", None, {}),
        (rgb(mask_overlay), "YOLO detections (green kept, red rejected)", None, {}),
        (np.clip(depth_m, 0, MAX_SCENE_DEPTH_M), "Metric depth (m)", "Depth (m)",
         {"cmap": "inferno_r"}),
        (np.clip(heights * 100, -15, 15), "Height above road plane (cm)", "Height (cm)",
         {"cmap": "turbo", "vmin": -15, "vmax": 15}),
        (np.ma.masked_where(~accepted_union, pothole_depth_m * 100),
         "Pothole depth below road (cm)", "Depth (cm)",
         {"cmap": "inferno", "vmin": 0, "vmax": max_d * 100}),
        (rgb(depth_overlay), "Pothole depth overlay", None, {}),
    ]
    for a, (im, title, cbar, kw) in zip(ax.ravel(), panels):
        shown = a.imshow(im, **kw)
        a.set_title(title)
        a.axis("off")
        if cbar:
            fig.colorbar(shown, ax=a, fraction=0.046, pad=0.04, label=cbar)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def process_image(path, models, device, args, out_dir):
    yolo, processor, depth_model = models
    os.makedirs(out_dir, exist_ok=True)

    img_bgr, K, mode = load_and_prepare(path, args.uncalibrated, args.hfov)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_bgr.shape[:2]
    th = size_thresholds(h, w)

    instances = run_yolo(yolo, img_bgr, device, th["min_mask"], args.conf)
    union = np.zeros((h, w), bool)
    for inst in instances:
        union |= inst["mask"]
    print(f"YOLO detections: {len(instances)}")

    depth_raw = run_depth(processor, depth_model, img_bgr, device)
    road = fit_road_plane(depth_raw, K, union, args.camera_height, th)
    depth_m = depth_raw * road["scale"]
    n_g = road["normal"]
    heights = height_map(depth_m, K, n_g, args.camera_height)
    road_px = np.abs(heights) < ROAD_BAND_M + ROAD_BAND_REL * depth_m

    d8 = cv2.normalize(np.clip(depth_m, 0, MAX_SCENE_DEPTH_M), None, 0, 255,
                       cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "depth.png"), cv2.applyColorMap(255 - d8, cv2.COLORMAP_INFERNO))
    hv = (np.clip(heights, -0.15, 0.15) / 0.3 + 0.5) * 255
    cv2.imwrite(os.path.join(out_dir, "road_height.png"),
                cv2.applyColorMap(hv.astype(np.uint8), cv2.COLORMAP_TURBO))

    st = th["scene_stride"]
    vs, us = np.mgrid[0:h:st, 0:w:st]
    vs, us = vs.ravel(), us.ravel()
    Zs = depth_m[vs, us].astype(np.float64)
    keep = (Zs > 0) & (Zs < MAX_SCENE_DEPTH_M)
    vs, us, Zs = vs[keep], us[keep], Zs[keep]
    scene = o3d.geometry.PointCloud()
    scene.points = o3d.utility.Vector3dVector(
        backproject(us.astype(np.float64), vs.astype(np.float64), Zs, K))
    scene.colors = o3d.utility.Vector3dVector(img_rgb[vs, us] / 255.0)
    o3d.io.write_point_cloud(os.path.join(out_dir, "scene.ply"), scene)

    results, rejected, labelled, geoms = [], [], [], [scene]
    accepted_union = np.zeros((h, w), bool)
    pothole_depth_m = np.zeros((h, w), np.float32)
    for i, inst in enumerate(instances, start=1):
        m = inst["mask"]
        tol = ON_ROAD_MAX_HEIGHT_M + ON_ROAD_REL_TOL * depth_m[m]
        on_road = (heights[m] < tol) & (heights[m] > -MAX_PLAUSIBLE_DEPTH_M - tol)
        inst["on_road_fraction"] = float(on_road.mean())
        reason = None
        if inst["on_road_fraction"] < MIN_ON_ROAD_FRACTION:
            reason = (f"not on the road surface ({inst['on_road_fraction']:.0%} of mask "
                      f"near road plane, median height {np.median(heights[m]):+.2f} m)")
        else:
            out, reason = measure_pothole(inst, depth_m, heights, road_px, union, K,
                                          n_g, i, th, mode)
        if reason:
            print(f"[rejected] detection {i} (conf {inst['yolo_conf']:.2f}): {reason}")
            rejected.append({"detection_id": i, "yolo_confidence": round(inst["yolo_conf"], 3),
                             "reason": reason})
            labelled.append((m, (0, 0, 255), f"#{i} rejected"))
            continue
        res, pcd, mesh, (pv, pu, pdepth) = out
        results.append(res)
        geoms += [pcd, mesh]
        accepted_union |= m
        pothole_depth_m[pv, pu] = np.maximum(pothole_depth_m[pv, pu], pdepth)
        labelled.append((m, (0, 200, 0), f"#{i} {res['depth_cm']:.1f}cm {res['confidence']}"))
        o3d.io.write_point_cloud(os.path.join(out_dir, f"pothole_{i}.ply"), pcd)

    mask_overlay = draw_overlay(img_bgr, labelled)
    cv2.imwrite(os.path.join(out_dir, "pothole_mask.png"), accepted_union.astype(np.uint8) * 255)
    cv2.imwrite(os.path.join(out_dir, "mask_overlay.jpg"), mask_overlay)

    # Depth below the road, inside accepted potholes only (black = not a pothole)
    max_d = max(float(np.percentile(pothole_depth_m[accepted_union], 99)), 0.01) \
        if accepted_union.any() else 0.01
    pd8 = (np.clip(pothole_depth_m / max_d, 0, 1) * 255).astype(np.uint8)
    pothole_color = cv2.applyColorMap(pd8, cv2.COLORMAP_INFERNO)
    pothole_color[~accepted_union] = 0
    cv2.imwrite(os.path.join(out_dir, "pothole_depth.png"), pothole_color)
    depth_overlay = img_bgr.copy()
    depth_overlay[accepted_union] = (0.35 * img_bgr[accepted_union]
                                     + 0.65 * pothole_color[accepted_union]).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "pothole_depth_overlay.png"), depth_overlay)
    save_summary(os.path.join(out_dir, "summary.png"), img_bgr, mask_overlay, depth_m,
                 heights, pothole_depth_m, accepted_union, depth_overlay, max_d)

    report = {
        "image": os.path.basename(path),
        "image_size": [w, h],
        "intrinsics_mode": mode,
        "depth_model": DEPTH_MODEL_IDS[args.depth_model],
        "camera_height_m": args.camera_height,
        "road_plane": {
            "raw_model_camera_height_m": round(road["d_raw"], 3),
            "scale_factor": round(road["scale"], 4),
            "camera_pitch_deg": round(road["pitch_deg"], 1),
            "inlier_ratio": round(road["inlier_ratio"], 3),
            "warnings": road["warnings"],
        },
        "scale_method": "road plane at camera_height (unvalidated prototype)",
        "potholes": results,
        "rejected_detections": rejected,
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(report, f, indent=2)

    for r in results:
        print(json.dumps(r, indent=2))
    print(f"Saved to {out_dir}/")

    if args.visualize and results:
        o3d.visualization.draw_geometries(geoms)
    return report


# ============================================================
# 7. MAIN (single image or folder)
# ============================================================

def collect_images(path):
    if os.path.isdir(path):
        files = [f for f in sorted(glob.glob(os.path.join(path, "*")))
                 if f.lower().endswith(IMAGE_EXTS)]
        if not files:
            raise FileNotFoundError(f"No images found in folder: {path}")
        return files
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image or folder not found: {path}")
    return [path]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=IMAGE_PATH, help="image file or folder of images")
    ap.add_argument("--model", default=YOLO_MODEL_PATH)
    ap.add_argument("--conf", type=float, default=YOLO_CONF,
                    help="minimum YOLO confidence threshold")
    ap.add_argument("--depth_model", choices=sorted(DEPTH_MODEL_IDS), default="large",
                    help="Depth Anything V2 metric size (large = most accurate, slowest)")
    ap.add_argument("--camera_height", type=float, default=CAMERA_HEIGHT_M,
                    help="camera height above road in metres (measure it!)")
    ap.add_argument("--uncalibrated", action="store_true",
                    help="image is NOT from the calibrated phone: use approximate intrinsics")
    ap.add_argument("--hfov", type=float, default=None,
                    help="assumed field of view in degrees along the image's long side "
                         f"(default {DEFAULT_HFOV_DEG:.1f}, the calibrated phone)")
    ap.add_argument("--visualize", action="store_true",
                    help="open an Open3D window (needs a desktop display)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    images = collect_images(args.image)
    models = load_models(args.model, args.depth_model, device)

    summary = []
    for i, path in enumerate(images, start=1):
        print(f"\n=========== [{i}/{len(images)}] {os.path.basename(path)} ===========")
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            rep = process_image(path, models, device, args, os.path.join(OUTPUT_DIR, stem))
            summary.append({"image": rep["image"], "status": "ok",
                            "intrinsics_mode": rep["intrinsics_mode"],
                            "potholes": rep["potholes"],
                            "rejected_detections": rep["rejected_detections"]})
        except Exception as e:
            traceback.print_exc()
            print(f"[FAILED] {path}: {e}")
            summary.append({"image": os.path.basename(path), "status": "failed",
                            "error": str(e)})

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "batch_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    ok = sum(s["status"] == "ok" for s in summary)
    print(f"\nDone: {ok}/{len(summary)} images processed. Summary: {OUTPUT_DIR}/batch_summary.json")


if __name__ == "__main__":
    main()
