import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# YOLO
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_PATH = "image.jpg"
YOLO_MODEL_PATH = str(Path(__file__).resolve().parent.parent / "best.pt")

OUTPUT_MASK = "pothole_mask.png"
OUTPUT_DEPTH = "depth_map.png"
OUTPUT_POTHOLE_DEPTH = "pothole_depth.png"
OUTPUT_COMBINED = "pothole_depth_overlay.png"


# ============================================================
# 1. CHECK DEVICE
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)


# ============================================================
# 2. LOAD IMAGE
# ============================================================

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {IMAGE_PATH}"
    )

# OpenCV -> RGB
image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

height, width = image.shape[:2]

print("\nImage size:")
print(f"Width  : {width}")
print(f"Height : {height}")


# ============================================================
# 3. LOAD YOLO SEGMENTATION MODEL
# ============================================================

print("\nLoading YOLO segmentation model...")

yolo_model = YOLO(YOLO_MODEL_PATH)

print("YOLO model loaded successfully.")


# ============================================================
# 4. RUN YOLO SEGMENTATION
# ============================================================

print("\nRunning YOLO segmentation...")

results = yolo_model.predict(
    source=image,
    device=device,
    conf=0.25,
    verbose=False
)

result = results[0]


# ============================================================
# 5. CREATE COMBINED POTHOLE MASK
# ============================================================

binary_mask = np.zeros(
    (height, width),
    dtype=np.uint8
)


# Check whether segmentation masks exist
if result.masks is None:

    raise ValueError(
        "YOLO did not produce segmentation masks. "
        "Make sure best.pt is a YOLO segmentation model."
    )


# ------------------------------------------------------------
# Extract all detected masks
# ------------------------------------------------------------

masks = result.masks.data.cpu().numpy()

print("\nNumber of detected potholes:", len(masks))


# ------------------------------------------------------------
# Combine all pothole masks
# ------------------------------------------------------------

for mask in masks:

    # YOLO mask is usually at model resolution.
    # Resize it back to original image resolution.

    mask_resized = cv2.resize(
        mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    # Convert to binary
    mask_binary = mask_resized > 0.5

    # Combine with existing mask
    binary_mask[mask_binary] = 255


# Convert to boolean mask for calculations
binary_mask_bool = binary_mask > 0


# ============================================================
# 6. CHECK MASK
# ============================================================

pothole_pixels = np.sum(
    binary_mask_bool
)

print(
    "Total pothole pixels:",
    pothole_pixels
)


if pothole_pixels == 0:

    raise ValueError(
        "No pothole was detected by YOLO."
    )


# ============================================================
# 7. SAVE YOLO MASK
# ============================================================

cv2.imwrite(
    OUTPUT_MASK,
    binary_mask
)

print(
    "\nYOLO pothole mask saved to:",
    OUTPUT_MASK
)


# ============================================================
# 8. LOAD MiDaS
# ============================================================

print("\nLoading MiDaS model...")

midas = torch.hub.load(
    "intel-isl/MiDaS",
    "DPT_Hybrid"
)

midas.to(device)
midas.eval()

print("MiDaS model loaded successfully.")


# ============================================================
# 9. LOAD MiDaS TRANSFORMATION
# ============================================================

midas_transforms = torch.hub.load(
    "intel-isl/MiDaS",
    "transforms"
)

transform = midas_transforms.dpt_transform


# ============================================================
# 10. PREPROCESS IMAGE FOR MiDaS
# ============================================================

input_batch = transform(
    image_rgb
)

input_batch = input_batch.to(
    device
)


# ============================================================
# 11. RUN MiDaS
# ============================================================

print("\nRunning MiDaS depth estimation...")

with torch.no_grad():

    prediction = midas(
        input_batch
    )

    # Resize depth prediction
    # back to original image size

    prediction = torch.nn.functional.interpolate(
        prediction.unsqueeze(1),
        size=(height, width),
        mode="bicubic",
        align_corners=False
    ).squeeze()


# Move from GPU to CPU
depth = prediction.cpu().numpy()


print("Depth map generated successfully.")


# ============================================================
# 12. NORMALIZE FULL DEPTH MAP
# ============================================================

depth_min = depth.min()
depth_max = depth.max()

depth_normalized = (
    (depth - depth_min)
    /
    (depth_max - depth_min + 1e-8)
)


depth_uint8 = (
    depth_normalized * 255
).astype(np.uint8)


# ============================================================
# 13. SAVE FULL DEPTH MAP
# ============================================================

cv2.imwrite(
    OUTPUT_DEPTH,
    depth_uint8
)

print(
    "\nFull depth map saved to:",
    OUTPUT_DEPTH
)


# ============================================================
# 14. EXTRACT MiDaS DEPTH INSIDE YOLO MASK
# ============================================================

pothole_depth_values = depth[
    binary_mask_bool
]


if len(pothole_depth_values) == 0:

    raise ValueError(
        "No valid pothole depth pixels found."
    )


print("\n========================================")
print("POTHOLE RELATIVE DEPTH STATISTICS")
print("========================================")

print(
    "Minimum :",
    np.min(pothole_depth_values)
)

print(
    "Maximum :",
    np.max(pothole_depth_values)
)

print(
    "Mean    :",
    np.mean(pothole_depth_values)
)

print(
    "Median  :",
    np.median(pothole_depth_values)
)


# ============================================================
# 15. CREATE POTHOLE-ONLY DEPTH MAP
# ============================================================

pothole_depth = np.zeros_like(
    depth,
    dtype=np.float32
)


pothole_depth[
    binary_mask_bool
] = depth[
    binary_mask_bool
]


# ============================================================
# 16. NORMALIZE POTHOLE DEPTH
# ============================================================

p_min = pothole_depth_values.min()
p_max = pothole_depth_values.max()


pothole_depth_normalized = np.zeros_like(
    pothole_depth,
    dtype=np.float32
)


pothole_depth_normalized[
    binary_mask_bool
] = (
    (
        pothole_depth[
            binary_mask_bool
        ]
        - p_min
    )
    /
    (
        p_max - p_min + 1e-8
    )
)


pothole_depth_uint8 = (
    pothole_depth_normalized * 255
).astype(np.uint8)


# ============================================================
# 17. SAVE POTHOLE DEPTH MAP
# ============================================================

cv2.imwrite(
    OUTPUT_POTHOLE_DEPTH,
    pothole_depth_uint8
)

print(
    "\nPothole depth map saved to:",
    OUTPUT_POTHOLE_DEPTH
)


# ============================================================
# 18. CREATE COLOR DEPTH MAP
# ============================================================

depth_color = cv2.applyColorMap(
    depth_uint8,
    cv2.COLORMAP_INFERNO
)


# ============================================================
# 19. CREATE POTHOLE DEPTH OVERLAY
# ============================================================

overlay = depth_color.copy()


# Remove everything outside pothole
overlay[
    ~binary_mask_bool
] = 0


# ============================================================
# 20. SAVE OVERLAY
# ============================================================

cv2.imwrite(
    OUTPUT_COMBINED,
    overlay
)

print(
    "\nPothole depth overlay saved to:",
    OUTPUT_COMBINED
)


# ============================================================
# 21. DISPLAY RESULTS
# ============================================================

plt.figure(
    figsize=(16, 10)
)


# ------------------------------------------------------------
# Original image
# ------------------------------------------------------------

plt.subplot(
    2,
    3,
    1
)

plt.imshow(
    image_rgb
)

plt.title(
    "Original Road Image"
)

plt.axis("off")


# ------------------------------------------------------------
# YOLO segmentation mask
# ------------------------------------------------------------

plt.subplot(
    2,
    3,
    2
)

plt.imshow(
    binary_mask,
    cmap="gray"
)

plt.title(
    "YOLO Pothole Segmentation"
)

plt.axis("off")


# ------------------------------------------------------------
# MiDaS depth
# ------------------------------------------------------------

plt.subplot(
    2,
    3,
    3
)

plt.imshow(
    depth_normalized,
    cmap="inferno"
)

plt.title(
    "MiDaS Relative Depth"
)

plt.axis("off")


# ------------------------------------------------------------
# Pothole-only depth
# ------------------------------------------------------------

plt.subplot(
    2,
    3,
    4
)

plt.imshow(
    pothole_depth_normalized,
    cmap="inferno"
)

plt.title(
    "Pothole Depth"
)

plt.axis("off")


# ------------------------------------------------------------
# Overlay
# ------------------------------------------------------------

plt.subplot(
    2,
    3,
    5
)

plt.imshow(
    cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB
    )
)

plt.title(
    "Pothole Depth Overlay"
)

plt.axis("off")


# ------------------------------------------------------------
# YOLO detection on original image
# ------------------------------------------------------------

plt.subplot(
    2,
    3,
    6
)

# YOLO's plotted result
yolo_visualization = result.plot()

yolo_visualization = cv2.cvtColor(
    yolo_visualization,
    cv2.COLOR_BGR2RGB
)

plt.imshow(
    yolo_visualization
)

plt.title(
    "YOLO Segmentation Result"
)

plt.axis("off")


plt.tight_layout()

plt.show()


# ============================================================
# 22. FINAL SUMMARY
# ============================================================

print("\n========================================")
print("PIPELINE COMPLETED")
print("========================================")

print("Input image       :", IMAGE_PATH)
print("YOLO model        :", YOLO_MODEL_PATH)

print("\nGenerated files:")

print("1.", OUTPUT_MASK)
print("2.", OUTPUT_DEPTH)
print("3.", OUTPUT_POTHOLE_DEPTH)
print("4.", OUTPUT_COMBINED)

print("\nDetected pothole pixels:", pothole_pixels)

print("\nRelative depth:")
print("Mean   :", np.mean(pothole_depth_values))
print("Median :", np.median(pothole_depth_values))