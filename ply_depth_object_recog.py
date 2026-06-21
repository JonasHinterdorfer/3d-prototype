from datetime import datetime

from PIL import Image
import numpy as np
import cv2
import open3d as o3d
from rembg import remove  # optional fallback, used only if depth is invalid everywhere


def ply_to_images(ply_path, img_width=640, img_height=480):
    """
    Load a PLY point cloud and rasterize it into:
      - color_image: HxWx3 uint8 BGR
      - depth_image: HxW uint16 (approx. depth in 'mm' units)
    """

    # Read point cloud
    pcd = o3d.io.read_point_cloud(ply_path)

    points = np.asarray(pcd.points)  # (N, 3)
    colors = np.asarray(pcd.colors)  # (N, 3), float in [0, 1] if present

    if points.size == 0:
        raise ValueError("Point cloud has no points")

    # If no colors, assign white
    if colors.size == 0:
        colors = np.ones_like(points)
    else:
        # Ensure colors match points length
        if colors.shape[0] != points.shape[0]:
            raise ValueError("Number of colors does not match number of points")

    # Normalize XY to image coordinates
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    # Basic sanity: keep only finite points
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x = x[valid]
    y = y[valid]
    z = z[valid]
    colors = colors[valid]

    if x.size == 0:
        raise ValueError("No valid (finite) points in point cloud")

    # Map XY to [0, W-1], [0, H-1]
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()

    # Avoid division by zero in degenerate cases
    if x_max == x_min:
        x_max = x_min + 1e-6
    if y_max == y_min:
        y_max = y_min + 1e-6

    u = (x - x_min) / (x_max - x_min)
    v = (y - y_min) / (y_max - y_min)

    u = np.clip((u * (img_width - 1)).astype(np.int32), 0, img_width - 1)
    v = np.clip((v * (img_height - 1)).astype(np.int32), 0, img_height - 1)

    # Initialize images
    depth_image = np.zeros((img_height, img_width), dtype=np.uint16)
    color_image = np.zeros((img_height, img_width, 3), dtype=np.uint8)

    # Z-buffer: keep nearest point per pixel
    # Work with float buffer for comparison, then convert to uint16 depth
    depth_buffer = np.full((img_height, img_width), np.inf, dtype=np.float32)

    # Colors in Open3D are float [0,1]; convert to uint8 RGB
    rgb_uint8 = (np.clip(colors, 0.0, 1.0) * 255.0).astype(np.uint8)

    for i in range(z.shape[0]):
        uu = u[i]
        vv = v[i]
        zz = z[i]

        if zz < depth_buffer[vv, uu]:
            depth_buffer[vv, uu] = zz
            # Store color as BGR for OpenCV
            r, g, b = rgb_uint8[i]
            color_image[vv, uu] = np.array([b, g, r], dtype=np.uint8)

    # Convert depth_buffer to a 16-bit depth image (scale so it's not all zeros)
    # Just scale relative depths into a millimeter-like range
    finite_mask = np.isfinite(depth_buffer)
    if np.any(finite_mask):
        min_z = depth_buffer[finite_mask].min()
        max_z = depth_buffer[finite_mask].max()
        if max_z == min_z:
            max_z = min_z + 1e-6
        # Normalize to [0, 1], then scale to [0, 5000] (e.g. 0–5m)
        norm_z = (depth_buffer - min_z) / (max_z - min_z)
        depth_mm = (norm_z * 5000.0).astype(np.uint16)
        depth_mm[~finite_mask] = 0
    else:
        depth_mm = np.zeros_like(depth_image, dtype=np.uint16)

    depth_image = depth_mm

    return color_image, depth_image


def calc_mask(color_image, depth_image):
    """
    Build a foreground mask using depth as primary cue and refine with GrabCut on RGB.
    color_image: HxWx3 BGR (uint8)
    depth_image: HxW   uint16 aligned to color
    Returns: HxW uint8 mask (0 background, 255 foreground)
    """
    time = datetime.now().timestamp()

    depth = depth_image.copy()
    color = color_image.copy()

    # Valid depth mask (ignore zeros)
    depth_valid = depth > 0
    if not np.any(depth_valid):
        # Fallback: use rembg if depth is completely invalid
        fg_bytes = remove(color, only_mask=True)
        output_image = Image.fromarray(fg_bytes)
        output_image.save(f"output/{time}_rembg.png")
        return fg_bytes

    # Use depth distribution to find "near" region:
    valid_depth_vals = depth[depth_valid]
    # 30th percentile as near/far threshold (heuristic)
    near_threshold = np.percentile(valid_depth_vals, 30.0)

    near_mask = np.zeros_like(depth, dtype=np.uint8)
    near_mask[np.logical_and(depth_valid, depth <= near_threshold)] = 255

    # Morphological cleanup on depth-based near mask
    kernel = np.ones((5, 5), np.uint8)
    near_mask = cv2.morphologyEx(near_mask, cv2.MORPH_CLOSE, kernel)
    near_mask = cv2.morphologyEx(near_mask, cv2.MORPH_OPEN, kernel)

    # Prepare GrabCut mask
    # Values: 0=BGD, 1=FGD, 2=PR_BGD, 3=PR_FGD
    grabcut_mask = np.full(near_mask.shape, cv2.GC_PR_BGD, dtype=np.uint8)

    # Sure foreground: near depth region
    grabcut_mask[near_mask == 255] = cv2.GC_FGD

    # Sure background: invalid depth (0) and very far points
    grabcut_mask[~depth_valid] = cv2.GC_BGD

    # Optionally, mark farthest depths as sure background
    far_threshold = np.percentile(valid_depth_vals, 90.0)
    grabcut_mask[np.logical_and(depth_valid, depth >= far_threshold)] = cv2.GC_BGD

    # Run GrabCut using mask initialization (no rectangle needed)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(color, grabcut_mask, None, bg_model, fg_model, 5, cv2.GC_INIT_WITH_MASK)

    # Convert GrabCut result to binary mask
    final_mask = np.where(
        (grabcut_mask == cv2.GC_FGD) | (grabcut_mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    # Final morphological smoothing
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel)

    # Save mask for inspection
    output_image = Image.fromarray(final_mask)
    output_image.save(f"output/{time}_mask.png")

    return final_mask


def draw_contours(mask, frame):
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.dilate(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    overlay = frame.copy()
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(overlay, [largest], -1, (0, 0, 255), 3)
    return overlay


if __name__ == "__main__":
    # Path to your PLY file
    PLY_PATH = "input.ply"

    # Load PLY and convert to color + depth images
    color_image, depth_image = ply_to_images(PLY_PATH, img_width=640, img_height=480)

    # Compute mask using depth + RGB
    mask = calc_mask(color_image, depth_image)

    # Draw contour on top of color image
    overlay = draw_contours(mask, color_image)

    # Show results
    cv2.namedWindow("PLY Segmentation", cv2.WINDOW_AUTOSIZE)
    cv2.imshow("PLY Segmentation", overlay)

    cv2.namedWindow("PLY Mask", cv2.WINDOW_AUTOSIZE)
    cv2.imshow("PLY Mask", mask)

    cv2.waitKey(0)
    cv2.destroyAllWindows()