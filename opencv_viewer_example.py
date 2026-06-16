## License: Apache 2.0. See LICENSE file in root directory.
## Copyright(c) 2015-2017 RealSense, Inc. All Rights Reserved.

###############################################
##      Open CV and Numpy integration        ##
###############################################

import pyrealsense2 as rs
import numpy as np
import cv2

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

config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

# Start streaming
pipeline.start(config)

paused = False
current_frame = None
current_depth_frame = None  # Store the depth frame for distance queries

# State for click-to-measure
click_point = None       # (x, y) of last click in paused mode
click_distance = None    # Distance in metres at that pixel

def mouse_callback(event, x, y, flags, param):
    """On left-click while paused, read the depth at (x, y)."""
    global click_point, click_distance
    if event == cv2.EVENT_LBUTTONDOWN and paused and current_depth_frame is not None:
        click_point = (x, y)
        # get_distance returns distance in metres; 0.0 means no valid reading
        dist = current_depth_frame.get_distance(x, y)
        click_distance = dist if dist > 0 else None

try:
    cv2.namedWindow('RealSense', cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback('RealSense', mouse_callback)

    while True:

        # Wait for a coherent pair of frames: depth and color (only if not paused)
        if not paused:
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            # Convert images to numpy arrays
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())

            # Apply colormap on depth image (image must be converted to 8-bit per pixel first)
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET
            )

            depth_colormap_dim = depth_colormap.shape
            color_colormap_dim = color_image.shape

            # If depth and color resolutions are different, resize color image to match depth image for display
            if depth_colormap_dim != color_colormap_dim:
                resized_color_image = cv2.resize(
                    color_image,
                    dsize=(depth_colormap_dim[1], depth_colormap_dim[0]),
                    interpolation=cv2.INTER_AREA,
                )
                images = np.hstack((resized_color_image, depth_colormap))
            else:
                images = np.hstack((color_image, depth_colormap))

            # Store the current frames for use while paused
            current_frame = color_image.copy()
            current_depth_frame = depth_frame  # keep live reference for get_distance()

            # Reset click annotation when a new live frame arrives
            click_point = None
            click_distance = None

        # ── Build the display frame ──────────────────────────────────────────
        if current_frame is not None:
            display_frame = current_frame.copy()

            if paused:
                # ── PAUSED banner ────────────────────────────────────────────
                cv2.putText(
                    display_frame, 'PAUSED - click a pixel to measure distance',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2
                )

                # ── Distance annotation at clicked pixel ─────────────────────
                if click_point is not None:
                    cx, cy = click_point

                    # Draw cross-hair marker
                    marker_color = (0, 255, 0)
                    marker_size  = 10
                    cv2.line(display_frame,
                             (cx - marker_size, cy), (cx + marker_size, cy),
                             marker_color, 2)
                    cv2.line(display_frame,
                             (cx, cy - marker_size), (cx, cy + marker_size),
                             marker_color, 2)
                    cv2.circle(display_frame, (cx, cy), marker_size, marker_color, 1)

                    # Build label
                    if click_distance is not None:
                        label = f"({cx}, {cy})  {click_distance:.3f} m"
                    else:
                        label = f"({cx}, {cy})  No depth data"

                    # Place label above the click point; clamp so it stays on screen
                    (tw, th), baseline = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                    )
                    text_x = max(0, min(cx - tw // 2, display_frame.shape[1] - tw - 4))
                    text_y = max(th + baseline + 4, cy - marker_size - 8)

                    # Background rectangle for readability
                    cv2.rectangle(
                        display_frame,
                        (text_x - 2, text_y - th - baseline),
                        (text_x + tw + 2, text_y + baseline),
                        (0, 0, 0), cv2.FILLED
                    )
                    cv2.putText(
                        display_frame, label,
                        (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0), 2
                    )

            cv2.imshow('RealSense', display_frame)

        # ── Key handling ─────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('p'):
            paused = not paused
            if not paused:
                # Clear annotations when resuming
                click_point    = None
                click_distance = None
            print(f"Stream {'PAUSED' if paused else 'RESUMED'} - Press 'p' to toggle, 'q' to quit")
        elif key == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()