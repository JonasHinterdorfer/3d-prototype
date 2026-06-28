from datetime import datetime

from PIL import Image
import pyrealsense2 as rs
import numpy as np
import cv2
from rembg import remove, new_session

# Configure depth and color streams
session = new_session("isnet-general-use")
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

config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16,  30)
config.enable_stream(rs.stream.color, 1280, 800, rs.format.bgr8, 30)

# Start streaming
pipeline.start(config)

paused = False
current_frame = None
generateMask = False

def calc_mask(frame):
    time = datetime.now().timestamp()
    fg_byts = remove(
        frame,
        session=session,
        alpha_matting=True,
        alpha_matting_foreground_threshold=240,
        alpha_matting_background_threshold=10,
        alpha_matting_erode_size=15,  # much lower — rembg erode + no CV2 dilation = tight mask
        only_mask=True
    )
    output_image = Image.fromarray(fg_byts)
    output_image.save(f"output/{time}.png")

    return fg_byts

def draw_contours(mask, frame):
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    overlay = frame.copy()
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(overlay, [largest], -1, (0, 0, 255), 1)
    return overlay

try:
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
            depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)

            depth_colormap_dim = depth_colormap.shape
            color_colormap_dim = color_image.shape

            # If depth and color resolutions are different, resize color image to match depth image for display
            if depth_colormap_dim != color_colormap_dim:
                resized_color_image = cv2.resize(color_image, dsize=(depth_colormap_dim[1], depth_colormap_dim[0]), interpolation=cv2.INTER_AREA)
                images = np.hstack((resized_color_image, depth_colormap))
            else:
                images = np.hstack(color_image)

            # Store the current frame
            current_frame = color_image

        # Show images
        cv2.namedWindow('RealSense', cv2.WINDOW_AUTOSIZE)

        if current_frame is not None:
            if paused:
                # Add text to indicate paused state

                display_frame = current_frame.copy()
                if not generateMask:
                    cv2.putText(display_frame, 'PAUSED', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    output_array = calc_mask(current_frame)
                    current_frame = draw_contours(output_array, display_frame)
                    display_frame = current_frame.copy()
                    generateMask = True

                cv2.putText(display_frame, 'PAUSED', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 120, 0), 2)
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
