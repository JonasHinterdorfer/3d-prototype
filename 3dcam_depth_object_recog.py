from datetime import datetime

from PIL import Image
import pyrealsense2 as rs
import numpy as np
import cv2
from rembg import remove  # kept as optional fallback, not used in main path

# Configure depth and color streams
pipeline = rs.pipeline()
config = rs.config()

# Get device product line for setting a supporting resolution
pipeline_wrapper = rs.pipeline_wrapper(pipeline)
pipeline_profile = config.resolve(pipeline_wrapper)
device = pipeline_profile.get_device()
device_product_line = str(device.get_info(rs.camera_info.product_line))

found_rgb = False
for s in device.sensors:
    if s.get_info(rs.camera_info.name) == 'RGB Camera':
        found_rgb = True
        break
if not found_rgb:
    print("The demo requires Depth camera with Color sensor")
    exit(0)

config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 1280, 800, rs.format.bgr8, 30)

# Start streaming
profile = pipeline.start(config)

# Align depth to color so both share the same resolution / intrinsics
align_to = rs.stream.color
align = rs.align(align_to)

paused = False
current_frame = None
current_depth = None
generateMask = False


def calc_mask(color_image, depth_image):
    """
    Build a foreground mask using depth as primary cue and refine with GrabCut on RGB.
    color_image: HxWx3 BGR (uint8)
    depth_image: HxW   z16 (uint16) aligned to color
    Returns: HxW uint8 mask (0 background, 255 foreground)
    """
    time = datetime.now().timestamp()

    # Ensure we have valid depth
    depth = depth_image.copy()
    color = color_image.copy()

    # Valid depth mask (ignore zeros)
    depth_valid = depth > 0
    if not np.any(depth_valid):
        # Fallback: use rembg if depth is completely invalid
        fg_bytes = remove(color, only_mask=True)
        output_image = Image.fromarray(fg_bytes)
        output_image.save(f"output/{time}.png")
        return fg_bytes

    # Use depth distribution to find "near" region:
    # take lower-percentile depths as foreground candidates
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
    output_image.save(f"output/{time}.png")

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


try:
    while True:

        # Wait for a coherent pair of frames: depth and color (only if not paused)
        if not paused:
            frames = pipeline.wait_for_frames()

            # Align depth to color
            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            if not depth_frame or not color_frame:
                continue

            # Convert images to numpy arrays
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())

            # For debugging / visualization you could still build a depth colormap here
            # depth_colormap = cv2.applyColorMap(
            #     cv2.convertScaleAbs(depth_image, alpha=0.03),
            #     cv2.COLORMAP_JET
            # )

            # Store the current frames (aligned)
            current_frame = color_image
            current_depth = depth_image

        # Show images
        cv2.namedWindow('RealSense', cv2.WINDOW_AUTOSIZE)

        if current_frame is not None:
            if paused:
                display_frame = current_frame.copy()
                if not generateMask and current_depth is not None:
                    # Indicate paused state (first in red while processing)
                    cv2.putText(display_frame, 'PAUSED', (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                    # Generate mask using depth + RGB and draw contour
                    output_array = calc_mask(current_frame, current_depth)
                    current_frame = draw_contours(output_array, display_frame)
                    display_frame = current_frame.copy()
                    generateMask = True

                # Overwrite with green PAUSED text after mask is generated
                cv2.putText(display_frame, 'PAUSED', (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 120, 0), 2)
                cv2.imshow('RealSense', display_frame)

            else:
                cv2.imshow('RealSense', current_frame)
                generateMask = False

        # Check for key press (p to pause/resume)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('p'):
            paused = not paused
            print(f"Stream {'PAUSED' if paused else 'RESUMED'} - Press 'p' to toggle, 'q' to quit")
        elif key == ord('q'):
            break

finally:
    # Stop streaming
    pipeline.stop()