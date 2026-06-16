## License: Apache 2.0. See LICENSE file in root directory.
## Copyright(c) 2015-2017 RealSense, Inc. All Rights Reserved.

###############################################
##  OpenCV + NumPy + RealSense D456 Viewer   ##
##  Features:                                ##
##    - Pause / resume stream (p)            ##
##    - Click pixel → depth in metres        ##
##    - Two-click pixel distance (3-D)       ##
##    - Live camera info overlay (i)         ##
###############################################

import math
import pyrealsense2 as rs
import numpy as np
import cv2

# ── Pipeline setup ─────────────────────────────────────────────────────────────
pipeline = rs.pipeline()
config   = rs.config()

pipeline_wrapper   = rs.pipeline_wrapper(pipeline)
pipeline_profile   = config.resolve(pipeline_wrapper)
device             = pipeline_profile.get_device()
device_product_line = str(device.get_info(rs.camera_info.product_line))

found_rgb = False
for s in device.sensors:
    if s.get_info(rs.camera_info.name) == 'RGB Camera':
        found_rgb = True
        break
if not found_rgb:
    print("The demo requires a Depth camera with a Color sensor")
    exit(0)

config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16,  30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

profile = pipeline.start(config)

# ── Gather static camera info once ─────────────────────────────────────────────
def get_camera_info(device):
    """Return a dict with every available rs.camera_info field."""
    info = {}
    fields = [
        ("Name",            rs.camera_info.name),
        ("Serial number",   rs.camera_info.serial_number),
        ("Firmware ver.",   rs.camera_info.firmware_version),
        ("Recommended FW",  rs.camera_info.recommended_firmware_version),
        ("Physical port",   rs.camera_info.physical_port),
        ("Debug op code",   rs.camera_info.debug_op_code),
        ("Advanced mode",   rs.camera_info.advanced_mode),
        ("Product ID (hex)",rs.camera_info.product_id),
        ("USB type desc.",  rs.camera_info.usb_type_descriptor),
        ("Product line",    rs.camera_info.product_line),
        ("ASIC serial",     rs.camera_info.asic_serial_number),
        ("Firmware type",   rs.camera_info.firmware_update_id),
        ("IP address",      rs.camera_info.ip_address),
    ]
    for label, field in fields:
        try:
            if device.supports(field):
                info[label] = device.get_info(field)
        except Exception:
            pass
    return info

static_info = get_camera_info(device)

# ── Depth sensor extra info ─────────────────────────────────────────────────────
depth_sensor = device.first_depth_sensor()
depth_scale  = depth_sensor.get_depth_scale()   # e.g. 0.001 (1 raw unit = 1 mm)

# ── Intrinsics (grabbed after first frame; populated in the loop) ───────────────
depth_intrinsics = None
color_intrinsics = None
depth_to_color_extrinsics = None

# ── Application state ───────────────────────────────────────────────────────────
paused             = False
show_info_overlay  = False
current_color_frame_rs  = None   # live rs frame
current_depth_frame_rs  = None
current_frame      = None        # numpy color image

# Click-to-measure state (single click)
click_point    = None
click_distance = None
click_3d       = None            # (X, Y, Z) in camera coords

# Two-point distance measurement
measure_points  = []             # list of up to 2 (x, y, dist, 3d) tuples
measure_result  = None           # float, distance in metres


# ── Helpers ─────────────────────────────────────────────────────────────────────
def pixel_to_3d(depth_frame_rs, intrin, x, y):
    """Deproject pixel (x,y) to 3-D camera-space point [X, Y, Z] in metres."""
    dist = depth_frame_rs.get_distance(x, y)
    if dist <= 0 or intrin is None:
        return None, None
    point = rs.rs2_deproject_pixel_to_point(intrin, [x, y], dist)
    return dist, point          # point = [X, Y, Z]


def euclidean_3d(p1, p2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))


def draw_label(img, text, pos, fg=(0, 255, 0), bg=(0, 0, 0), scale=0.55, thickness=2):
    """Draw a label with a filled-rectangle background."""
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = pos
    x = max(0, min(x, img.shape[1] - tw - 6))
    y = max(th + bl + 4, min(y, img.shape[0] - 4))
    cv2.rectangle(img, (x - 2, y - th - bl), (x + tw + 2, y + bl), bg, cv2.FILLED)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thickness)


def draw_crosshair(img, cx, cy, color=(0, 255, 0), size=12):
    cv2.line(img,   (cx - size, cy), (cx + size, cy), color, 2)
    cv2.line(img,   (cx, cy - size), (cx, cy + size), color, 2)
    cv2.circle(img, (cx, cy), size,  color, 1)


# ── Mouse callback ───────────────────────────────────────────────────────────────
def mouse_callback(event, x, y, flags, param):
    global click_point, click_distance, click_3d
    global measure_points, measure_result

    if event != cv2.EVENT_LBUTTONDOWN:
        return
    if not paused or current_depth_frame_rs is None or depth_intrinsics is None:
        return

    dist, pt3d = pixel_to_3d(current_depth_frame_rs, depth_intrinsics, x, y)

    # ── Right-click (simulated via Shift+click) clears measurements
    # Single-click: first point OR second point of two-point distance
    if len(measure_points) < 2:
        measure_points.append((x, y, dist, pt3d))
        if len(measure_points) == 2:
            # Compute 3-D Euclidean distance between the two points
            p1 = measure_points[0][3]
            p2 = measure_points[1][3]
            if p1 is not None and p2 is not None:
                measure_result = euclidean_3d(p1, p2)
            else:
                measure_result = None
    else:
        # Third click → reset two-point measurement, start fresh
        measure_points  = [(x, y, dist, pt3d)]
        measure_result  = None

    # Single-click annotation (always updated)
    click_point    = (x, y)
    click_distance = dist
    click_3d       = pt3d


# ── Info overlay renderer ────────────────────────────────────────────────────────
def render_info_overlay(img, depth_frame_rs, color_frame_rs):
    """Draw a semi-transparent panel with all camera data in the top-left."""
    lines = []

    # --- Static device info ---
    lines.append("=== DEVICE ===")
    for k, v in static_info.items():
        lines.append(f"  {k}: {v}")

    lines.append("")
    lines.append(f"  Depth scale: {depth_scale:.6f} m/unit")

    # --- Intrinsics ---
    if depth_intrinsics:
        di = depth_intrinsics
        lines.append("")
        lines.append("=== DEPTH INTRINSICS ===")
        lines.append(f"  Resolution : {di.width} x {di.height}")
        lines.append(f"  fx / fy    : {di.fx:.4f} / {di.fy:.4f}")
        lines.append(f"  ppx / ppy  : {di.ppx:.4f} / {di.ppy:.4f}")
        lines.append(f"  Distortion : {di.model}")
        lines.append(f"  Coeffs     : {[f'{c:.4f}' for c in di.coeffs]}")
        fov = rs.rs2_fov(di)
        lines.append(f"  FOV (H/V)  : {fov[0]:.1f}° / {fov[1]:.1f}°")

    if color_intrinsics:
        ci = color_intrinsics
        lines.append("")
        lines.append("=== COLOR INTRINSICS ===")
        lines.append(f"  Resolution : {ci.width} x {ci.height}")
        lines.append(f"  fx / fy    : {ci.fx:.4f} / {ci.fy:.4f}")
        lines.append(f"  ppx / ppy  : {ci.ppx:.4f} / {ci.ppy:.4f}")
        lines.append(f"  Distortion : {ci.model}")
        lines.append(f"  Coeffs     : {[f'{c:.4f}' for c in ci.coeffs]}")
        fov = rs.rs2_fov(ci)
        lines.append(f"  FOV (H/V)  : {fov[0]:.1f}° / {fov[1]:.1f}°")

    if depth_to_color_extrinsics:
        ex = depth_to_color_extrinsics
        R  = [f"{v:.4f}" for v in ex.rotation]
        T  = [f"{v:.4f}" for v in ex.translation]
        lines.append("")
        lines.append("=== DEPTH→COLOR EXTRINSICS ===")
        lines.append(f"  Rotation   : {R[:3]}")
        lines.append(f"               {R[3:6]}")
        lines.append(f"               {R[6:9]}")
        lines.append(f"  Translation: {T}  [m]")

    # --- Per-frame metadata ---
    if depth_frame_rs:
        lines.append("")
        lines.append("=== DEPTH FRAME METADATA ===")
        meta_fields = [
            ("Frame #",       rs.frame_metadata_value.frame_counter),
            ("Timestamp (ms)",rs.frame_metadata_value.frame_timestamp),
            ("Sensor TS",     rs.frame_metadata_value.sensor_timestamp),
            ("Exposure (µs)", rs.frame_metadata_value.actual_exposure),
            ("Gain",          rs.frame_metadata_value.gain_level),
            ("Auto-exposure", rs.frame_metadata_value.auto_exposure),
            ("Time of arrival",rs.frame_metadata_value.time_of_arrival),
            ("Temperature °C",rs.frame_metadata_value.temperature),
            ("Laser power",   rs.frame_metadata_value.laser_power),
            ("Laser mode",    rs.frame_metadata_value.laser_power_mode),
            ("White balance", rs.frame_metadata_value.white_balance),
        ]
        for label, field in meta_fields:
            try:
                if depth_frame_rs.supports_frame_metadata(field):
                    val = depth_frame_rs.get_frame_metadata(field)
                    lines.append(f"  {label}: {val}")
            except Exception:
                pass

    # --- Draw semi-transparent panel ---
    panel_w = 380
    line_h  = 18
    panel_h = len(lines) * line_h + 16
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, min(panel_h, img.shape[0])), (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.80, img, 0.20, 0, img)

    for i, line in enumerate(lines):
        y_pos = 14 + i * line_h
        if y_pos + 4 > img.shape[0]:
            break
        color = (180, 220, 255) if line.startswith("===") else (220, 220, 220)
        cv2.putText(img, line, (6, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)


# ── Main loop ────────────────────────────────────────────────────────────────────
try:
    cv2.namedWindow('RealSense', cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback('RealSense', mouse_callback)

    while True:
        if not paused:
            frames = pipeline.wait_for_frames()

            # Align depth to color so pixels correspond 1-to-1
            align               = rs.align(rs.stream.color)
            aligned_frames      = align.process(frames)
            depth_frame_rs      = aligned_frames.get_depth_frame()
            color_frame_rs      = aligned_frames.get_color_frame()

            if not depth_frame_rs or not color_frame_rs:
                continue

            # Grab intrinsics once (they don't change)
            if depth_intrinsics is None:
                depth_intrinsics = depth_frame_rs.profile.as_video_stream_profile().intrinsics
                color_intrinsics = color_frame_rs.profile.as_video_stream_profile().intrinsics
                depth_to_color_extrinsics = (
                    depth_frame_rs.profile.get_extrinsics_to(color_frame_rs.profile)
                )

            current_depth_frame_rs = depth_frame_rs
            current_color_frame_rs = color_frame_rs
            current_frame          = np.asanyarray(color_frame_rs.get_data()).copy()

            # Clear stale click annotations on new live frame
            click_point    = None
            click_distance = None
            click_3d       = None
            measure_points = []
            measure_result = None

        # ── Build display frame ───────────────────────────────────────────────
        if current_frame is None:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            continue

        display = current_frame.copy()

        if paused:
            # ── PAUSED banner ────────────────────────────────────────────────
            cv2.putText(display,
                        'PAUSED  |  click=measure  |  i=info  |  p=resume  |  q=quit',
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2)

            # ── Single-pixel annotation ───────────────────────────────────────
            if click_point is not None:
                cx, cy = click_point
                draw_crosshair(display, cx, cy, (0, 255, 0))

                if click_distance:
                    x3, y3, z3 = click_3d
                    draw_label(display,
                               f"({cx},{cy})  depth={click_distance:.3f}m  "
                               f"XYZ=({x3:.3f},{y3:.3f},{z3:.3f})",
                               (cx - 100, cy - 18))
                else:
                    draw_label(display, f"({cx},{cy})  No depth",
                               (cx - 60, cy - 18), fg=(0, 100, 255))

            # ── Two-point distance measurement ───────────────────────────────
            for idx, (px, py, pd, p3d) in enumerate(measure_points):
                color = (0, 165, 255) if idx == 0 else (255, 80, 0)
                draw_crosshair(display, px, py, color, 10)
                label = f"P{idx+1} ({px},{py})"
                if pd:
                    label += f" {pd:.3f}m"
                draw_label(display, label, (px + 14, py - 6), fg=color)

            if len(measure_points) == 2:
                p1x, p1y = measure_points[0][:2]
                p2x, p2y = measure_points[1][:2]
                # Draw connecting line
                cv2.line(display, (p1x, p1y), (p2x, p2y), (255, 255, 0), 2)
                mid = ((p1x + p2x) // 2, (p1y + p2y) // 2)
                if measure_result is not None:
                    draw_label(display, f"3D dist = {measure_result:.4f} m",
                               (mid[0] - 80, mid[1] - 12),
                               fg=(255, 255, 0), bg=(60, 60, 0))
                else:
                    draw_label(display, "3D dist = N/A (no depth)",
                               (mid[0] - 80, mid[1] - 12),
                               fg=(0, 100, 255), bg=(0, 0, 60))

        else:
            cv2.putText(display,
                        'LIVE  |  p=pause  |  i=info  |  q=quit',
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 200, 0), 2)

        # ── Info overlay (toggleable) ─────────────────────────────────────────
        if show_info_overlay and depth_intrinsics is not None:
            render_info_overlay(display,
                                current_depth_frame_rs,
                                current_color_frame_rs)

        cv2.imshow('RealSense', display)

        # ── Key handling ──────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('p'):
            paused = not paused
            if not paused:
                click_point    = None
                click_distance = None
                click_3d       = None
                measure_points = []
                measure_result = None
            print(f"Stream {'PAUSED' if paused else 'RESUMED'}")
        elif key == ord('i'):
            show_info_overlay = not show_info_overlay
        elif key == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
