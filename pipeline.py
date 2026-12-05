"""
Road Health Monitoring - Full pipeline
Image -> undistort -> YOLO segmentation -> MiDaS -> scale recovery
      -> 3D point cloud (Open3D) -> RANSAC road plane -> pothole geometry
      -> confidence flags

IMPORTANT: MiDaS output is relative inverse depth, NOT metres.
This script recovers an approximate metric scale from the known camera
height (SCALE_METHOD = "camera_height"). That is a PROTOTYPE assumption and
must be validated against physically measured potholes (MAE / RMSE) before
you trust any number in centimetres.
"""

import os
import json
import argparse

import cv2
import numpy as np
import torch
import open3d as o3d
from ultralytics import YOLO

# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_PATH = "img1.jpg"
YOLO_MODEL_PATH = "best.pt"
OUTPUT_DIR = "output"

# Height of the camera optical centre above the road surface, in metres.
# MEASURE THIS with a tape measure for every capture setup.
CAMERA_HEIGHT_M = 1.20

# Calibration (from your chessboard run, CALIB_FIX_K3 + zero tangential)
CALIB_W, CALIB_H = 4000, 3000
K_CALIB = np.array([[2.93458303e+03, 0.0, 2.03883972e+03],
                    [0.0, 2.93947398e+03, 1.53518714e+03],
                    [0.0, 0.0, 1.0]], dtype=np.float64)
DIST = np.array([0.10103511, -0.20863587, 0.0, 0.0, 0.0], dtype=np.float64)
CALIB_RMS_PX = 0.498

YOLO_CONF = 0.25
MIN_MASK_PIXELS = 500          # ignore tiny masks
SCENE_STRIDE = 8               # subsampling for the whole-scene cloud
MAX_SCENE_DEPTH_M = 15.0       # drop far-away points from the scene cloud
RING_MAX_POINTS = 200_000      # max road points used for plane fitting
PLANE_THRESHOLD_M = 0.01       # RANSAC inlier distance (metres)
DEPTH_PERCENTILE = 95          # robust pothole depth statistic

# Set True only after you have validated the scale with ground truth
SCALE_VALIDATED = False

VISUALIZE = False              # True needs a desktop display (not Colab)

rng = np.random.default_rng(0)


# ============================================================
# 1. IMAGE LOADING + UNDISTORTION
# ============================================================

def load_and_undistort(path):
    # Same flag as in calibration: raw sensor orientation, no EXIF rotation
    img = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")

    h, w = img.shape[:2]
    K = K_CALIB.copy()

    if (w, h) != (CALIB_W, CALIB_H):
        sx, sy = w / CALIB_W, h / CALIB_H
        if abs(sx - sy) > 1e-3:
            raise ValueError(
                f"Image is {w}x{h}; calibration is {CALIB_W}x{CALIB_H}. "
                "Aspect ratio differs, so the calibration cannot be reused."
            )
        K[0, :] *= sx
        K[1, :] *= sy
        print(f"[info] Image {w}x{h} differs from calibration; K scaled by {sx:.4f}")

    undistorted = cv2.undistort(img, K, DIST, None, K)
    return undistorted, K


# ============================================================
# 2. YOLO SEGMENTATION (per-instance masks)
# ============================================================

def run_yolo(model, img_bgr, device):
    h, w = img_bgr.shape[:2]
    res = model.predict(source=img_bgr, device=device, conf=YOLO_CONF, verbose=False)[0]

    if res.masks is None or len(res.masks) == 0:
        raise ValueError("YOLO found no pothole masks (is best.pt a -seg model?).")

    confs = res.boxes.conf.cpu().numpy()
    instances = []
    # Polygons are in original-image pixel coordinates, so no letterbox issues
    for poly, conf in zip(res.masks.xy, confs):
        if len(poly) < 3:
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [poly.astype(np.int32)], 1)
        if m.sum() < MIN_MASK_PIXELS:
            continue
        instances.append({"mask": m.astype(bool), "yolo_conf": float(conf)})

    if not instances:
        raise ValueError("All YOLO masks were smaller than MIN_MASK_PIXELS.")
    return instances


# ============================================================
# 3. MiDaS (relative inverse depth)
# ============================================================

def run_midas(img_bgr, device):
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    midas = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid")
    midas.to(device).eval()
    transform = torch.hub.load("intel-isl/MiDaS", "transforms").dpt_transform

    batch = transform(rgb).to(device)
    with torch.no_grad():
        pred = midas(batch)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
        ).squeeze()
    disparity = pred.cpu().numpy().astype(np.float32)
    return disparity


def disparity_to_unit_depth(disparity):
    """MiDaS predicts inverse depth (larger = closer), up to unknown scale.
    depth_unit = 1/disparity is depth in ARBITRARY units."""
    eps = 1e-4 * float(disparity.max())
    return 1.0 / np.maximum(disparity, eps)


# ============================================================
# 4. GEOMETRY HELPERS
# ============================================================

def backproject(u, v, Z, K):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    return np.stack([X, Y, Z], axis=1)


def kernel(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def ring_mask(mask, union_mask):
    """Road pixels around a pothole, excluding every pothole mask."""
    s = np.sqrt(mask.sum())
    r_out = int(max(30, 0.6 * s))
    r_in = int(max(5, 0.1 * s))
    outer = cv2.dilate(mask.astype(np.uint8), kernel(r_out)) > 0
    inner = cv2.dilate(union_mask.astype(np.uint8), kernel(r_in)) > 0
    return outer & ~inner


def fit_plane(points, threshold):
    """RANSAC plane n.x + d = 0 with |n| = 1, oriented so the camera
    (origin) is on the positive side. Signed distance > 0 = above road."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    model, inliers = pcd.segment_plane(
        distance_threshold=threshold, ransac_n=3, num_iterations=2000
    )
    n = np.array(model[:3], dtype=np.float64)
    norm = np.linalg.norm(n)
    n /= norm
    d = model[3] / norm
    if d < 0:
        n, d = -n, -d
    return n, d, np.asarray(inliers)


def subsample(idx_arrays, max_n):
    n = len(idx_arrays[0])
    if n <= max_n:
        return idx_arrays
    sel = rng.choice(n, max_n, replace=False)
    return tuple(a[sel] for a in idx_arrays)


# ============================================================
# 5. SCALE RECOVERY (prototype: known camera height)
# ============================================================

def recover_scale(unit_depth, masks, K):
    """The perpendicular distance from the camera centre to the road plane
    equals the camera height (independent of pitch). So scale = H / d_unit.
    Limitations: assumes depth ~ 1/disparity with zero shift, and a
    correctly measured camera height."""
    h, w = unit_depth.shape
    union = np.zeros((h, w), bool)
    for m in masks:
        union |= m
    ring = np.zeros((h, w), bool)
    for m in masks:
        ring |= ring_mask(m, union)

    vs, us = np.nonzero(ring)
    if len(vs) < 1000:
        raise ValueError("Too few road pixels around potholes for scale recovery.")
    vs, us = subsample((vs, us), RING_MAX_POINTS)

    Z = unit_depth[vs, us].astype(np.float64)
    pts = backproject(us.astype(np.float64), vs.astype(np.float64), Z, K)

    thr = 0.02 * float(np.median(Z))          # threshold in unit space
    n, d_unit, inl = fit_plane(pts, thr)
    scale = CAMERA_HEIGHT_M / d_unit
    print(f"[scale] plane distance (unit space) = {d_unit:.4f}  ->  scale = {scale:.4f} m/unit")
    print(f"[scale] road-plane inlier ratio = {len(inl) / len(pts):.2f}")
    return scale


# ============================================================
# 6. MEASURE ONE POTHOLE
# ============================================================

def measure_pothole(mask, yolo_conf, depth_m, union_mask, K, img_rgb, idx):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    # ---- local road plane from the ring around this pothole ----
    ring = ring_mask(mask, union_mask)
    rv, ru = np.nonzero(ring)
    if len(rv) < 500:
        return None
    rv, ru = subsample((rv, ru), RING_MAX_POINTS)
    road_pts = backproject(ru.astype(np.float64), rv.astype(np.float64),
                           depth_m[rv, ru].astype(np.float64), K)
    n, d, inl = fit_plane(road_pts, PLANE_THRESHOLD_M)
    inlier_ratio = len(inl) / len(road_pts)
    plane_rms = float(np.sqrt(np.mean((road_pts[inl] @ n + d) ** 2)))

    # ---- pothole 3D points ----
    v, u = np.nonzero(mask)
    Z = depth_m[v, u].astype(np.float64)
    valid = np.isfinite(Z) & (Z > 0)
    v, u, Z = v[valid], u[valid], Z[valid]
    pts = backproject(u.astype(np.float64), v.astype(np.float64), Z, K)

    signed = pts @ n + d            # >0 above road, <0 below road
    depth_below = -signed           # pothole depth per point (m)

    # ---- depth (robust statistic, only points below the plane) ----
    below = depth_below[depth_below > 0]
    if len(below) < 50:
        return None
    depth_m_val = float(np.percentile(below, DEPTH_PERCENTILE))

    # ---- footprint on the road plane ----
    # Intersect each pixel ray with the road plane
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], axis=1)
    denom = rays @ n
    t = -d / np.where(np.abs(denom) < 1e-9, np.nan, denom)      # depth on plane
    ok = np.isfinite(t) & (t > 0)
    plane_pts = rays[ok] * t[ok, None]

    # Per-pixel footprint area on the plane: Z^2 / (fx*fy) / |n_z|
    nz = max(abs(n[2]), 1e-3)
    pix_area = (t[ok] ** 2) / (fx * fy) / nz
    area_m2 = float(pix_area.sum())

    # Volume = sum(depth_i * footprint_i) over points below the plane
    d_ok = np.clip(depth_below[ok], 0, None)
    volume_m3 = float((d_ok * pix_area).sum())

    # ---- length / width via oriented bounding rectangle ----
    e1 = np.cross(n, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(n, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    xy = np.stack([plane_pts @ e1, plane_pts @ e2], axis=1).astype(np.float32)
    (_, _), (rw, rh), _ = cv2.minAreaRect(xy)
    length_m, width_m = float(max(rw, rh)), float(min(rw, rh))

    # ---- confidence (project engineering rule, not a standard) ----
    score = 0
    score += 25 if yolo_conf > 0.8 else 0
    score += 20 if len(pts) >= 2000 else 0
    score += 25 if inlier_ratio > 0.7 else 0
    score += 20 if plane_rms < 0.01 else 0
    score += 10 if CALIB_RMS_PX <= 0.5 else 0
    confidence = "HIGH" if score >= 80 else "MEDIUM" if score >= 60 else "LOW"
    if not SCALE_VALIDATED and confidence == "HIGH":
        confidence = "MEDIUM"      # metric scale not yet validated vs ground truth

    result = {
        "pothole_id": idx,
        "yolo_confidence": round(yolo_conf, 3),
        "depth_cm": round(depth_m_val * 100, 2),
        "length_m": round(length_m, 3),
        "width_m": round(width_m, 3),
        "area_m2": round(area_m2, 4),
        "volume_m3": round(volume_m3, 5),
        "mask_pixels": int(mask.sum()),
        "plane_inlier_ratio": round(inlier_ratio, 3),
        "plane_rms_m": round(plane_rms, 4),
        "confidence_score": score,
        "confidence": confidence,
        "scale_validated": SCALE_VALIDATED,
    }

    # ---- Open3D geometry for this pothole ----
    dnorm = np.clip(depth_below / (np.percentile(below, 99) + 1e-9), 0, 1)
    cmap = cv2.applyColorMap((dnorm * 255).astype(np.uint8).reshape(-1, 1),
                             cv2.COLORMAP_INFERNO).reshape(-1, 3)[:, ::-1] / 255.0
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cmap)

    # A small quad showing the fitted road plane at the pothole location
    c = plane_pts.mean(axis=0)
    half = max(length_m, width_m, 0.5)
    quad = np.array([c + half * (a * e1 + b * e2)
                     for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(quad)
    mesh.triangles = o3d.utility.Vector3iVector([[0, 1, 2], [0, 2, 3], [2, 1, 0], [3, 2, 0]])
    mesh.paint_uniform_color([0.3, 0.6, 1.0])

    return result, pcd, mesh


# ============================================================
# 7. MAIN
# ============================================================

def main(image_path, yolo_path, camera_height):
    global CAMERA_HEIGHT_M
    CAMERA_HEIGHT_M = camera_height
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # 1. Load + undistort
    img_bgr, K = load_and_undistort(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_bgr.shape[:2]
    print(f"Image (undistorted): {w}x{h}")

    # 2. YOLO
    print("Running YOLO segmentation...")
    instances = run_yolo(YOLO(yolo_path), img_bgr, device)
    masks = [i["mask"] for i in instances]
    union = np.zeros((h, w), bool)
    for m in masks:
        union |= m
    print("Potholes detected:", len(instances))
    cv2.imwrite(os.path.join(OUTPUT_DIR, "pothole_mask.png"), union.astype(np.uint8) * 255)

    # 3. MiDaS
    print("Running MiDaS...")
    disparity = run_midas(img_bgr, device)
    unit_depth = disparity_to_unit_depth(disparity)
    d8 = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "midas_disparity.png"),
                cv2.applyColorMap(d8, cv2.COLORMAP_INFERNO))

    # 4. Scale recovery
    scale = recover_scale(unit_depth, masks, K)
    depth_m = unit_depth * scale

    # 5. Whole-scene point cloud (subsampled)
    vs, us = np.mgrid[0:h:SCENE_STRIDE, 0:w:SCENE_STRIDE]
    vs, us = vs.ravel(), us.ravel()
    Zs = depth_m[vs, us].astype(np.float64)
    keep = (Zs > 0) & (Zs < MAX_SCENE_DEPTH_M)
    vs, us, Zs = vs[keep], us[keep], Zs[keep]
    scene = o3d.geometry.PointCloud()
    scene.points = o3d.utility.Vector3dVector(
        backproject(us.astype(np.float64), vs.astype(np.float64), Zs, K))
    scene.colors = o3d.utility.Vector3dVector(img_rgb[vs, us] / 255.0)
    o3d.io.write_point_cloud(os.path.join(OUTPUT_DIR, "scene.ply"), scene)

    # 6. Measure each pothole
    results, geoms = [], [scene]
    for i, inst in enumerate(instances, start=1):
        out = measure_pothole(inst["mask"], inst["yolo_conf"], depth_m,
                              union, K, img_rgb, i)
        if out is None:
            print(f"[warn] Pothole {i}: not enough valid points, skipped.")
            continue
        res, pcd, mesh = out
        results.append(res)
        geoms += [pcd, mesh]
        o3d.io.write_point_cloud(os.path.join(OUTPUT_DIR, f"pothole_{i}.ply"), pcd)

    with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
        json.dump({"camera_height_m": CAMERA_HEIGHT_M,
                   "scale_m_per_unit": float(scale),
                   "scale_method": "camera_height (unvalidated prototype)",
                   "potholes": results}, f, indent=2)

    print("\n================ RESULTS ================")
    for r in results:
        print(json.dumps(r, indent=2))
    print(f"\nSaved to ./{OUTPUT_DIR}/ (scene.ply, pothole_*.ply, results.json)")

    if VISUALIZE and results:
        o3d.visualization.draw_geometries(geoms)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=IMAGE_PATH)
    ap.add_argument("--model", default=YOLO_MODEL_PATH)
    ap.add_argument("--camera_height", type=float, default=CAMERA_HEIGHT_M,
                    help="camera height above road in metres (measure it!)")
    args = ap.parse_args()
    main(args.image, args.model, args.camera_height)