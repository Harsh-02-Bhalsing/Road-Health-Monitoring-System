
import cv2
import numpy as np
import glob
import os

# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_FOLDER = "calibration_images"
OUTPUT_FILE = "camera_calibration.npz"

# Number of INNER corners, not number of squares
CHESSBOARD_SIZE = (9, 6)

# Actual side length of one square, in millimetres
SQUARE_SIZE_MM = 29.0


# ============================================================
# 1. PREPARE CHESSBOARD 3D POINTS
# ============================================================

objp = np.zeros(
    (CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3),
    np.float32
)

objp[:, :2] = np.mgrid[
    0:CHESSBOARD_SIZE[0],
    0:CHESSBOARD_SIZE[1]
].T.reshape(-1, 2)

objp *= SQUARE_SIZE_MM

object_points = []
image_points = []

image_files = sorted(
    glob.glob(os.path.join(IMAGE_FOLDER, "*.jpg"))
    + glob.glob(os.path.join(IMAGE_FOLDER, "*.jpeg"))
    + glob.glob(os.path.join(IMAGE_FOLDER, "*.png"))
)

if not image_files:
    raise FileNotFoundError(
        f"No calibration images found in {IMAGE_FOLDER}"
    )

image_size = None
successful_images = 0

# Improve corner accuracy
criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)


# ============================================================
# 2. DETECT CHESSBOARD CORNERS
# ============================================================

for filename in image_files:
    image = cv2.imread(filename)

    if image is None:
        print("Could not read:", filename)
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    current_size = (gray.shape[1], gray.shape[0])

    if image_size is None:
        image_size = current_size
    elif current_size != image_size:
        print("Skipping image with different resolution:", filename)
        continue

    found, corners = cv2.findChessboardCorners(
        gray,
        CHESSBOARD_SIZE,
        None
    )

    if found:
        refined_corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria
        )

        object_points.append(objp.copy())
        image_points.append(refined_corners)

        successful_images += 1
        print("Chessboard detected:", filename)
    else:
        print("Chessboard NOT detected:", filename)


# ============================================================
# 3. CALCULATE CAMERA PARAMETERS
# ============================================================

print("\nSuccessfully detected:", successful_images)

if successful_images < 10:
    raise ValueError(
        "Use at least 10 good calibration images. "
        "15-25 varied views are recommended."
    )

rms_error, camera_matrix, distortion_coeffs, rvecs, tvecs = (
    cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None
    )
)


# ============================================================
# 4. EXTRACT fx, fy, cx, cy
# ============================================================

fx = camera_matrix[0, 0]
fy = camera_matrix[1, 1]

cx = camera_matrix[0, 2]
cy = camera_matrix[1, 2]

print("\n========== CAMERA CALIBRATION ==========")
print("Image resolution:", image_size)

print(f"fx = {fx:.4f}")
print(f"fy = {fy:.4f}")
print(f"cx = {cx:.4f}")
print(f"cy = {cy:.4f}")

print("\nCamera intrinsic matrix K:")
print(camera_matrix)

print("\nDistortion coefficients:")
print(distortion_coeffs)

print("\nCalibration RMS reprojection error:", rms_error)


# ============================================================
# 5. SAVE CALIBRATION PARAMETERS
# ============================================================

np.savez(
    OUTPUT_FILE,
    camera_matrix=camera_matrix,
    distortion_coeffs=distortion_coeffs,
    image_width=image_size[0],
    image_height=image_size[1],
    rms_error=rms_error,
    square_size_mm=SQUARE_SIZE_MM
)

print("\nCalibration saved to:", OUTPUT_FILE)
