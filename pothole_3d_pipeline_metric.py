"""
Road Health Monitoring - Full pipeline (any image size, single image or folder)

Image -> (undistort) -> YOLO segmentation -> Depth Anything V2 METRIC OUTDOOR
      -> camera-height sanity check -> 3D point cloud (Open3D) -> RANSAC road plane -> pothole geometry
      -> confidence flags

Usage:
  python pothole_3d_pipeline.py --image road.jpg --model best.pt --camera_height 1.20
  python pothole_3d_pipeline.py --image test_images/ --model best.pt --camera_height 1.20
  python pothole_3d_pipeline.py --image road.jpg --depth_model base   # small | base | large

INTRINSICS (how the camera matrix is chosen for each image):
  * 4:3 landscape or 3:4 portrait image -> assumed to come from the calibrated
    phone; K is scaled to the image size and the image is undistorted.
  * any other shape, or --uncalibrated  -> approximate K from an assumed field
    of view, NO undistortion, results flagged "approximate" and confidence LOW.
  Use --uncalibrated for any 4:3 image that did NOT come from your calibrated phone.

IMPORTANT: this version uses the Depth Anything V2 *metric outdoor* model, which
outputs depth in metres directly (trained on synthetic Virtual KITTI 2 driving
scenes, max depth 80 m). No scale recovery is applied. Your measured camera
height is used only as a SANITY CHECK: the road plane fitted to the metric depth
should sit at about that distance from the camera. Use --align_height to rescale
the depth so the plane matches the camera height exactly. Either way, validate
against physically measured potholes before trusting any number in centimetres.
"""

import os
import glob
import json
import argparse
import traceback

import cv2
import numpy as np
import torch
import open3d as o3d
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLO

# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_PATH = "input/harsh_camera/img1.jpg"          # a file OR a folder of images
YOLO_MODEL_PATH = "models/best.pt"
OUTPUT_DIR = "output_metric"

# Depth Anything V2 METRIC OUTDOOR checkpoints (Hugging Face transformers format).
# License differs per size/page: check the model card of the one you use.
DEPTH_MODELS = {
    "small": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
}
DEFAULT_DEPTH_MODEL = "large"

# Height of the camera optical centre above the road, in metres. MEASURE IT.
# (Only a sanity check here, unless --align_height is used.)
CAMERA_HEIGHT_M = 0.6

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

YOLO_CONF = 0.25
RING_MAX_POINTS = 200_000
MAX_SCENE_DEPTH_M = 15.0
PLANE_THRESHOLD_M = 0.01
DEPTH_PERCENTILE = 95
SCALE_VALIDATED = False           # set True only after validating vs ground truth
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

rng = np.random.default_rng(0)


def size_thresholds(h, w):
    """Pixel-count thresholds that scale with image resolution."""
    px = h * w
    return {
        "min_mask": max(50, int(4e-5 * px)),
        "ring_scale_min": max(200, int(8e-5 * px)),
        "ring_local_min": max(100, int(4e-5 * px)),
        "valid_pts_good": max(300, int(1.7e-4 * px)),
        "scene_stride": max(1, int(round(max(h, w) / 500))),
    }


# ============================================================
# 1. IMAGE LOADING + INTRINSICS + UNDISTORTION
# ============================================================

def load_and_prepare(path, force_uncalibrated=False, hfov_deg=None):
    # EXIF orientation applied -> the image is upright for YOLO / the depth model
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

def load_models(yolo_path, depth_key, device):
    print("Loading YOLO...")
    yolo = YOLO(yolo_path)
    repo = DEPTH_MODELS[depth_key]
    print(f"Loading Depth Anything V2 ({repo})...")
    processor = AutoImageProcessor.from_pretrained(repo)
    depth_model = AutoModelForDepthEstimation.from_pretrained(repo).to(device).eval()
    return yolo, depth_model, processor


def run_yolo(model, img_bgr, device, min_mask):
    h, w = img_bgr.shape[:2]
    res = model.predict(source=img_bgr, device=device, conf=YOLO_CONF, verbose=False)[0]
    if res.masks is None or len(res.masks) == 0:
        raise ValueError("YOLO found no pothole masks (is best.pt a -seg model?).")

    confs = res.boxes.conf.cpu().numpy()
    instances = []
    for poly, conf in zip(res.masks.xy, confs):   # polygons in image pixel coords
        if len(poly) < 3:
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [poly.astype(np.int32)], 1)
        if m.sum() < min_mask:
            continue
        instances.append({"mask": m.astype(bool), "yolo_conf": float(conf)})
    if not instances:
        raise ValueError("All YOLO masks were too small.")
    return instances


def run_depth(depth_model, processor, img_bgr, device):
    """Depth Anything V2 metric outdoor: returns depth in METRES (H x W)."""
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        pred = depth_model(**inputs).predicted_depth          # (1, H', W') metres
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
        ).squeeze()
    depth = np.nan_to_num(pred.cpu().numpy().astype(np.float32), nan=0.0)
    return np.clip(depth, 0.0, None)


# ============================================================
# 3. GEOMETRY HELPERS
# ============================================================

def backproject(u, v, Z, K):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return np.stack([(u - cx) * Z / fx, (v - cy) * Z / fy, Z], axis=1)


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
    """RANSAC plane n.x + d = 0, |n| = 1, camera (origin) on the positive side.
    Signed distance > 0 = above road, < 0 = below road."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    model, inliers = pcd.segment_plane(distance_threshold=threshold,
                                       ransac_n=3, num_iterations=2000)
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
# 4. CAMERA-HEIGHT SANITY CHECK (metric depth needs no scale recovery)
# ============================================================

def check_camera_height(depth_m, masks, K, th):
    """Fit the road plane (ring around the potholes) to the METRIC depth. The
    perpendicular distance from the camera centre to that plane is the camera
    height implied by the depth model. Compare it with the measured height."""
    h, w = depth_m.shape
    union = np.zeros((h, w), bool)
    for m in masks:
        union |= m
    ring = np.zeros((h, w), bool)
    for m in masks:
        ring |= ring_mask(m, union)

    vs, us = np.nonzero(ring)
    if len(vs) < th["ring_scale_min"]:
        raise ValueError("Too few road pixels around potholes for the height check.")
    vs, us = subsample((vs, us), RING_MAX_POINTS)

    Z = depth_m[vs, us].astype(np.float64)
    valid = Z > 0
    vs, us, Z = vs[valid], us[valid], Z[valid]
    pts = backproject(us.astype(np.float64), vs.astype(np.float64), Z, K)
    n, d_implied, inl = fit_plane(pts, 0.02 * float(np.median(Z)))
    inlier_ratio = len(inl) / len(pts)
    return float(d_implied), float(inlier_ratio)


# ============================================================
# 5. MEASURE ONE POTHOLE
# ============================================================

def measure_pothole(mask, yolo_conf, depth_m, union_mask, K, idx, th, mode):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    ring = ring_mask(mask, union_mask)
    rv, ru = np.nonzero(ring)
    if len(rv) < th["ring_local_min"]:
        return None
    rv, ru = subsample((rv, ru), RING_MAX_POINTS)
    road_pts = backproject(ru.astype(np.float64), rv.astype(np.float64),
                           depth_m[rv, ru].astype(np.float64), K)
    n, d, inl = fit_plane(road_pts, PLANE_THRESHOLD_M)
    inlier_ratio = len(inl) / len(road_pts)
    plane_rms = float(np.sqrt(np.mean((road_pts[inl] @ n + d) ** 2)))

    v, u = np.nonzero(mask)
    Z = depth_m[v, u].astype(np.float64)
    valid = np.isfinite(Z) & (Z > 0)
    v, u, Z = v[valid], u[valid], Z[valid]
    pts = backproject(u.astype(np.float64), v.astype(np.float64), Z, K)

    depth_below = -(pts @ n + d)          # >0 = below the road plane
    below = depth_below[depth_below > 0]
    if len(below) < 50:
        return None
    depth_val = float(np.percentile(below, DEPTH_PERCENTILE))

    # Footprint on the road plane (intersect each pixel ray with the plane)
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], axis=1)
    denom = rays @ n
    t = -d / np.where(np.abs(denom) < 1e-9, np.nan, denom)
    ok = np.isfinite(t) & (t > 0)
    plane_pts = rays[ok] * t[ok, None]
    nz = max(abs(n[2]), 1e-3)
    pix_area = (t[ok] ** 2) / (fx * fy) / nz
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

    # Confidence (project engineering rule, not a standard)
    score = 0
    score += 25 if yolo_conf > 0.8 else 0
    score += 20 if len(pts) >= th["valid_pts_good"] else 0
    score += 25 if inlier_ratio > 0.7 else 0
    score += 20 if plane_rms < 0.01 else 0
    score += 10 if (mode == "calibrated" and CALIB_RMS_PX <= 0.5) else 0
    confidence = "HIGH" if score >= 80 else "MEDIUM" if score >= 60 else "LOW"
    if mode != "calibrated":
        confidence = "LOW"                 # camera intrinsics are only a guess
    elif not SCALE_VALIDATED and confidence == "HIGH":
        confidence = "MEDIUM"              # metric scale not validated yet

    result = {
        "pothole_id": idx,
        "yolo_confidence": round(yolo_conf, 3),
        "depth_cm": round(depth_val * 100, 2),
        "length_m": round(length_m, 3),
        "width_m": round(width_m, 3),
        "area_m2": round(area_m2, 4),
        "volume_m3": round(volume_m3, 5),
        "mask_pixels": int(mask.sum()),
        "plane_inlier_ratio": round(inlier_ratio, 3),
        "plane_rms_m": round(plane_rms, 4),
        "confidence_score": score,
        "confidence": confidence,
        "intrinsics_mode": mode,
        "scale_validated": SCALE_VALIDATED,
    }

    dnorm = np.clip(depth_below / (np.percentile(below, 99) + 1e-9), 0, 1)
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
    return result, pcd, mesh


# ============================================================
# 6. PROCESS ONE IMAGE
# ============================================================

def process_image(path, models, device, args, out_dir):
    yolo, depth_model, processor = models
    os.makedirs(out_dir, exist_ok=True)

    img_bgr, K, mode = load_and_prepare(path, args.uncalibrated, args.hfov)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_bgr.shape[:2]
    th = size_thresholds(h, w)

    instances = run_yolo(yolo, img_bgr, device, th["min_mask"])
    masks = [i["mask"] for i in instances]
    union = np.zeros((h, w), bool)
    for m in masks:
        union |= m
    print(f"Potholes detected: {len(instances)}")

    cv2.imwrite(os.path.join(out_dir, "pothole_mask.png"), union.astype(np.uint8) * 255)
    ov = img_bgr.copy()
    ov[union] = (0.5 * ov[union] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "mask_overlay.jpg"), ov)

    depth_m = run_depth(depth_model, processor, img_bgr, device)       # metres
    pos = depth_m[depth_m > 0]
    print(f"[depth] metric depth range {pos.min():.2f}-{pos.max():.2f} m, "
          f"median {np.median(pos):.2f} m")
    d8 = cv2.normalize(depth_m, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "depth_metric.png"),
                cv2.applyColorMap(255 - d8, cv2.COLORMAP_INFERNO))   # near = bright

    implied_h, plane_inl = check_camera_height(depth_m, masks, K, th)
    height_ratio = implied_h / args.camera_height
    print(f"[height check] model-implied camera height {implied_h:.3f} m vs measured "
          f"{args.camera_height:.3f} m (ratio {height_ratio:.2f}, road-plane inlier "
          f"ratio {plane_inl:.2f})")
    if not 0.75 <= height_ratio <= 1.33:
        print("[warn] implied height differs from measured by more than ~25%: the "
              "metric depth scale is probably off for this camera/scene.")
    scale = 1.0
    if args.align_height:
        scale = args.camera_height / implied_h
        depth_m = depth_m * scale
        print(f"[align] depth rescaled by {scale:.3f} to match the measured camera height")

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

    results, geoms = [], [scene]
    for i, inst in enumerate(instances, start=1):
        out = measure_pothole(inst["mask"], inst["yolo_conf"], depth_m,
                              union, K, i, th, mode)
        if out is None:
            print(f"[warn] Pothole {i}: not enough valid points, skipped.")
            continue
        res, pcd, mesh = out
        results.append(res)
        geoms += [pcd, mesh]
        o3d.io.write_point_cloud(os.path.join(out_dir, f"pothole_{i}.ply"), pcd)

    report = {
        "image": os.path.basename(path),
        "image_size": [w, h],
        "depth_model": DEPTH_MODELS[args.depth_model],
        "intrinsics_mode": mode,
        "camera_height_m": args.camera_height,
        "scale_method": ("metric model, aligned to camera height" if args.align_height
                         else "metric model, no scale recovery (height check only)"),
        "applied_scale_factor": float(scale),
        "implied_camera_height_m": round(implied_h, 4),
        "height_ratio_implied_over_measured": round(height_ratio, 3),
        "height_check_plane_inlier_ratio": round(plane_inl, 3),
        "potholes": results,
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
    ap.add_argument("--camera_height", type=float, default=CAMERA_HEIGHT_M,
                    help="camera height above road in metres (sanity check; "
                         "used for rescaling only with --align_height)")
    ap.add_argument("--align_height", action="store_true",
                    help="rescale the metric depth so the fitted road plane sits at "
                         "--camera_height from the camera")
    ap.add_argument("--depth_model", choices=list(DEPTH_MODELS), default=DEFAULT_DEPTH_MODEL,
                    help="Depth Anything V2 size: small (Apache-2.0), base or large (non-commercial)")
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
                            "potholes": rep["potholes"]})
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
