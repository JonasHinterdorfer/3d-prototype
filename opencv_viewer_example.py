## License: Apache 2.0. See LICENSE file in root directory.
## Copyright(c) 2015-2017 RealSense, Inc. All Rights Reserved.

###############################################
##  OpenCV + NumPy + RealSense D456 Viewer   ##
##  Features:                                ##
##    - Pause / resume stream (p)            ##
##    - Click pixel → depth + XYZ coords     ##
##    - Two-click 3D distance measurement    ##
##    - Separate info window (i)             ##
##    - Scroll-wheel zoom with pan (drag)    ##
###############################################

import math
import pyrealsense2 as rs
import numpy as np
import cv2

# ── Pipeline setup ─────────────────────────────────────────────────────────────
pipeline = rs.pipeline()
config   = rs.config()

pipeline_wrapper    = rs.pipeline_wrapper(pipeline)
pipeline_profile    = config.resolve(pipeline_wrapper)
device              = pipeline_profile.get_device()
device_product_line = str(device.get_info(rs.camera_info.product_line))

found_rgb = False
for s in device.sensors:
    if s.get_info(rs.camera_info.name) == 'RGB Camera':
        found_rgb = True
        break
if not found_rgb:
    print("The demo requires a Depth camera with a Color sensor")
    exit(0)

config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16,  30)
config.enable_stream(rs.stream.color, 1280, 800, rs.format.bgr8, 30)

profile = pipeline.start(config)

# ── Gather static camera info ──────────────────────────────────────────────────
def get_camera_info(dev):
    info = {}
    fields = [
        ("Name",             rs.camera_info.name),
        ("Serial number",    rs.camera_info.serial_number),
        ("Firmware ver.",    rs.camera_info.firmware_version),
        ("Recommended FW",   rs.camera_info.recommended_firmware_version),
        ("Physical port",    rs.camera_info.physical_port),
        ("Debug op code",    rs.camera_info.debug_op_code),
        ("Advanced mode",    rs.camera_info.advanced_mode),
        ("Product ID (hex)", rs.camera_info.product_id),
        ("USB type desc.",   rs.camera_info.usb_type_descriptor),
        ("Product line",     rs.camera_info.product_line),
        ("ASIC serial",      rs.camera_info.asic_serial_number),
        ("Firmware type",    rs.camera_info.firmware_update_id),
        ("IP address",       rs.camera_info.ip_address),
    ]
    for label, field in fields:
        try:
            if dev.supports(field):
                info[label] = dev.get_info(field)
        except Exception:
            pass
    return info

static_info  = get_camera_info(device)
depth_sensor = device.first_depth_sensor()
depth_scale  = depth_sensor.get_depth_scale()

# ── Intrinsics / extrinsics (filled after first frame) ─────────────────────────
depth_intrinsics          = None
color_intrinsics          = None
depth_to_color_extrinsics = None

# ── App state ──────────────────────────────────────────────────────────────────
paused              = False
show_info_window    = False

current_frame           = None
current_depth_frame_rs  = None
current_color_frame_rs  = None

# Single-click annotation
click_point    = None
click_distance = None
click_3d       = None

# Two-point distance measurement
measure_points = []   # up to 2 × (x, y, dist, pt3d)
measure_result = None

# ── Zoom / pan state ───────────────────────────────────────────────────────────
ZOOM_MIN  = 1.0
ZOOM_MAX  = 8.0
ZOOM_STEP = 0.15          # per scroll tick

zoom_level   = 1.0
pan_offset   = [0.0, 0.0]  # (ox, oy) in *source* pixels
pan_dragging = False
pan_last     = (0, 0)


def clamp_pan(frame_h, frame_w):
    """Keep the viewport inside the image."""
    view_h = frame_h / zoom_level
    view_w = frame_w / zoom_level
    pan_offset[0] = max(0.0, min(pan_offset[0], frame_w - view_w))
    pan_offset[1] = max(0.0, min(pan_offset[1], frame_h - view_h))


def apply_zoom(img):
    """Crop the zoomed region and upscale to original display size."""
    if zoom_level <= 1.0:
        return img.copy(), 1.0, 0.0, 0.0
    h, w = img.shape[:2]
    view_w = int(w / zoom_level)
    view_h = int(h / zoom_level)
    ox = int(pan_offset[0])
    oy = int(pan_offset[1])
    ox = max(0, min(ox, w - view_w))
    oy = max(0, min(oy, h - view_h))
    crop = img[oy:oy + view_h, ox:ox + view_w]
    out  = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
    return out, zoom_level, float(ox), float(oy)


def screen_to_source(sx, sy, frame_w, frame_h):
    """Convert a display-window pixel (sx,sy) → original-image pixel."""
    if zoom_level <= 1.0:
        return sx, sy
    view_w = frame_w / zoom_level
    view_h = frame_h / zoom_level
    ox = pan_offset[0]
    oy = pan_offset[1]
    x = int(ox + sx * view_w / frame_w)
    y = int(oy + sy * view_h / frame_h)
    return x, y


# ── Helpers ────────────────────────────────────────────────────────────────────
def pixel_to_3d(depth_frame_rs, intrin, x, y):
    dist = depth_frame_rs.get_distance(x, y)
    if dist <= 0 or intrin is None:
        return None, None
    pt = rs.rs2_deproject_pixel_to_point(intrin, [x, y], dist)
    return dist, pt


def euclidean_3d(p1, p2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))


def draw_label(img, text, pos, fg=(0, 255, 0), bg=(0, 0, 0),
               scale=0.55, thickness=2):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = pos
    x = max(0, min(x, img.shape[1] - tw - 6))
    y = max(th + bl + 4, min(y, img.shape[0] - 4))
    cv2.rectangle(img, (x - 2, y - th - bl), (x + tw + 2, y + bl), bg, cv2.FILLED)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thickness)


def draw_crosshair(img, cx, cy, color=(0, 255, 0), size=12):
    cv2.line(img,   (cx - size, cy), (cx + size, cy), color, 2)
    cv2.line(img,   (cx, cy - size), (cx, cy + size), color, 2)
    cv2.circle(img, (cx, cy), size, color, 1)


# ── Source-space → display-space coordinate mapping ───────────────────────────
def src_to_disp(sx, sy, frame_w, frame_h):
    """Map a source-pixel to the display pixel after zoom/pan."""
    if zoom_level <= 1.0:
        return sx, sy
    view_w = frame_w / zoom_level
    view_h = frame_h / zoom_level
    ox = pan_offset[0]
    oy = pan_offset[1]
    dx = int((sx - ox) * frame_w / view_w)
    dy = int((sy - oy) * frame_h / view_h)
    return dx, dy


# ── Info window renderer ───────────────────────────────────────────────────────
INFO_WIN = 'Camera Info'

def build_info_image(depth_frame_rs, color_frame_rs):
    """Render all camera data onto a tall image for the info window."""
    lines = []

    lines.append("=== DEVICE ===")
    for k, v in static_info.items():
        lines.append(f"  {k}: {v}")
    lines.append(f"  Depth scale: {depth_scale:.6f} m/unit")

    if depth_intrinsics:
        di = depth_intrinsics
        fov = rs.rs2_fov(di)
        lines += [
            "",
            "=== DEPTH INTRINSICS ===",
            f"  Resolution : {di.width} x {di.height}",
            f"  fx / fy    : {di.fx:.4f} / {di.fy:.4f}",
            f"  ppx / ppy  : {di.ppx:.4f} / {di.ppy:.4f}",
            f"  Distortion : {di.model}",
            f"  Coeffs     : {[f'{c:.4f}' for c in di.coeffs]}",
            f"  FOV (H/V)  : {fov[0]:.1f}° / {fov[1]:.1f}°",
        ]

    if color_intrinsics:
        ci = color_intrinsics
        fov = rs.rs2_fov(ci)
        lines += [
            "",
            "=== COLOR INTRINSICS ===",
            f"  Resolution : {ci.width} x {ci.height}",
            f"  fx / fy    : {ci.fx:.4f} / {ci.fy:.4f}",
            f"  ppx / ppy  : {ci.ppx:.4f} / {ci.ppy:.4f}",
            f"  Distortion : {ci.model}",
            f"  Coeffs     : {[f'{c:.4f}' for c in ci.coeffs]}",
            f"  FOV (H/V)  : {fov[0]:.1f}° / {fov[1]:.1f}°",
        ]

    if depth_to_color_extrinsics:
        ex = depth_to_color_extrinsics
        R  = [f"{v:.4f}" for v in ex.rotation]
        T  = [f"{v:.4f}" for v in ex.translation]
        lines += [
            "",
            "=== DEPTH→COLOR EXTRINSICS ===",
            f"  Rotation   : {R[:3]}",
            f"               {R[3:6]}",
            f"               {R[6:9]}",
            f"  Translation: {T}  [m]",
        ]

    if depth_frame_rs:
        lines += ["", "=== DEPTH FRAME METADATA ==="]
        meta_fields = [
            ("Frame #",        rs.frame_metadata_value.frame_counter),
            ("Timestamp (ms)", rs.frame_metadata_value.frame_timestamp),
            ("Sensor TS",      rs.frame_metadata_value.sensor_timestamp),
            ("Exposure (µs)",  rs.frame_metadata_value.actual_exposure),
            ("Gain",           rs.frame_metadata_value.gain_level),
            ("Auto-exposure",  rs.frame_metadata_value.auto_exposure),
            ("Time of arrival",rs.frame_metadata_value.time_of_arrival),
            ("Temperature °C", rs.frame_metadata_value.temperature),
            ("Laser power",    rs.frame_metadata_value.laser_power),
            ("Laser mode",     rs.frame_metadata_value.laser_power_mode),
            ("White balance",  rs.frame_metadata_value.white_balance),
        ]
        for label, field in meta_fields:
            try:
                if depth_frame_rs.supports_frame_metadata(field):
                    val = depth_frame_rs.get_frame_metadata(field)
                    lines.append(f"  {label}: {val}")
            except Exception:
                pass

    # ── Live click data ───────────────────────────────────────────────────────
    lines += ["", "=== LAST CLICKED PIXEL ==="]
    if click_point:
        cx, cy = click_point
        lines.append(f"  Pixel      : ({cx}, {cy})")
        if click_distance:
            x3, y3, z3 = click_3d
            lines.append(f"  Depth      : {click_distance:.4f} m")
            lines.append(f"  3D (X,Y,Z) : ({x3:.4f}, {y3:.4f}, {z3:.4f}) m")
        else:
            lines.append("  Depth      : No valid depth")
    else:
        lines.append("  (click a pixel while paused)")

    lines += ["", "=== TWO-POINT MEASUREMENT ==="]
    for idx, (px, py, pd, p3d) in enumerate(measure_points):
        label = f"  P{idx+1}: ({px},{py})"
        if pd:
            x3, y3, z3 = p3d
            label += f"  depth={pd:.4f}m  XYZ=({x3:.4f},{y3:.4f},{z3:.4f})"
        lines.append(label)
    if measure_result is not None:
        lines.append(f"  3D Distance: {measure_result:.4f} m")
    elif len(measure_points) == 0:
        lines.append("  (click two pixels while paused)")

    # ── Render onto black canvas ──────────────────────────────────────────────
    line_h   = 20
    img_w    = 560
    img_h    = max(600, len(lines) * line_h + 24)
    canvas   = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    canvas[:] = (28, 28, 28)

    for i, line in enumerate(lines):
        y_pos = 16 + i * line_h
        if y_pos + 4 > img_h:
            break
        color = (100, 200, 255) if line.startswith("===") else (210, 210, 210)
        cv2.putText(canvas, line, (6, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1)

    return canvas


# ── Mouse callback (main window) ───────────────────────────────────────────────
def mouse_callback(event, x, y, flags, param):
    global click_point, click_distance, click_3d
    global measure_points, measure_result
    global pan_dragging, pan_last, zoom_level, pan_offset

    frame_h = current_frame.shape[0] if current_frame is not None else 480
    frame_w = current_frame.shape[1] if current_frame is not None else 640

    # ── Scroll to zoom ────────────────────────────────────────────────────────
    if event == cv2.EVENT_MOUSEWHEEL:
        old_zoom = zoom_level
        if flags > 0:
            zoom_level = min(ZOOM_MAX, zoom_level + ZOOM_STEP)
        else:
            zoom_level = max(ZOOM_MIN, zoom_level - ZOOM_STEP)

        # Zoom toward the cursor position
        if zoom_level != old_zoom:
            # cursor in source coords before zoom change
            sx_old = pan_offset[0] + x * (frame_w / frame_w) / old_zoom
            sy_old = pan_offset[1] + y * (frame_h / frame_h) / old_zoom
            # recompute so that same source pixel stays under cursor
            pan_offset[0] = sx_old - x / zoom_level
            pan_offset[1] = sy_old - y / zoom_level
            clamp_pan(frame_h, frame_w)
        return

    # ── Middle-button / right-button drag to pan ──────────────────────────────
    if event == cv2.EVENT_MBUTTONDOWN or event == cv2.EVENT_RBUTTONDOWN:
        pan_dragging = True
        pan_last = (x, y)
        return
    if event in (cv2.EVENT_MBUTTONUP, cv2.EVENT_RBUTTONUP):
        pan_dragging = False
        return
    if event == cv2.EVENT_MOUSEMOVE and pan_dragging:
        dx = (pan_last[0] - x) / zoom_level
        dy = (pan_last[1] - y) / zoom_level
        pan_offset[0] += dx
        pan_offset[1] += dy
        clamp_pan(frame_h, frame_w)
        pan_last = (x, y)
        return

    # ── Left-click: measure (paused only) ────────────────────────────────────
    if event == cv2.EVENT_LBUTTONDOWN:
        if not paused or current_depth_frame_rs is None or depth_intrinsics is None:
            return

        # Map display pixel → original source pixel
        sx, sy = screen_to_source(x, y, frame_w, frame_h)
        sx = max(0, min(sx, frame_w - 1))
        sy = max(0, min(sy, frame_h - 1))

        dist, pt3d = pixel_to_3d(current_depth_frame_rs, depth_intrinsics, sx, sy)

        if len(measure_points) < 2:
            measure_points.append((sx, sy, dist, pt3d))
            if len(measure_points) == 2:
                p1 = measure_points[0][3]
                p2 = measure_points[1][3]
                if p1 is not None and p2 is not None:
                    measure_result = euclidean_3d(p1, p2)
                else:
                    measure_result = None
        else:
            measure_points  = [(sx, sy, dist, pt3d)]
            measure_result  = None

        click_point    = (sx, sy)
        click_distance = dist
        click_3d       = pt3d


# ── Main loop ──────────────────────────────────────────────────────────────────
try:
    cv2.namedWindow('RealSense', cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback('RealSense', mouse_callback)

    while True:
        if not paused:
            frames = pipeline.wait_for_frames()

            align          = rs.align(rs.stream.color)
            aligned_frames = align.process(frames)
            depth_frame_rs = aligned_frames.get_depth_frame()
            color_frame_rs = aligned_frames.get_color_frame()

            if not depth_frame_rs or not color_frame_rs:
                continue

            if depth_intrinsics is None:
                depth_intrinsics = (
                    depth_frame_rs.profile.as_video_stream_profile().intrinsics
                )
                color_intrinsics = (
                    color_frame_rs.profile.as_video_stream_profile().intrinsics
                )
                depth_to_color_extrinsics = (
                    depth_frame_rs.profile.get_extrinsics_to(color_frame_rs.profile)
                )

            current_depth_frame_rs = depth_frame_rs
            current_color_frame_rs = color_frame_rs
            current_frame          = np.asanyarray(color_frame_rs.get_data()).copy()

            click_point    = None
            click_distance = None
            click_3d       = None
            measure_points = []
            measure_result = None

        if current_frame is None:
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        frame_h, frame_w = current_frame.shape[:2]

        # ── Apply zoom / pan to the raw frame ─────────────────────────────────
        display, _, ox, oy = apply_zoom(current_frame)

        # ── Overlay: status bar ───────────────────────────────────────────────
        if paused:
            status = (f'PAUSED | zoom={zoom_level:.1f}x | '
                      f'LClick=measure | RDrag=pan | Scroll=zoom | i=info | p=resume | q=quit')
            cv2.putText(display, status, (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 255), 2)
        else:
            status = (f'LIVE | zoom={zoom_level:.1f}x | '
                      f'Scroll=zoom | RDrag=pan | p=pause | i=info | q=quit')
            cv2.putText(display, status, (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 200, 0), 2)

        # ── Draw measurement annotations (map source coords → display coords) ─
        if paused:
            # Single-pixel crosshair
            if click_point is not None:
                dx, dy = src_to_disp(click_point[0], click_point[1], frame_w, frame_h)
                draw_crosshair(display, dx, dy, (0, 255, 0))
                if click_distance:
                    x3, y3, z3 = click_3d
                    draw_label(display,
                               f"({click_point[0]},{click_point[1]})  "
                               f"d={click_distance:.3f}m  "
                               f"XYZ=({x3:.3f},{y3:.3f},{z3:.3f})",
                               (dx - 100, dy - 18))
                else:
                    draw_label(display,
                               f"({click_point[0]},{click_point[1]})  No depth",
                               (dx - 60, dy - 18), fg=(0, 100, 255))

            # Two-point measurement
            disp_pts = []
            for idx, (px, py, pd, p3d) in enumerate(measure_points):
                color = (0, 165, 255) if idx == 0 else (255, 80, 0)
                ddx, ddy = src_to_disp(px, py, frame_w, frame_h)
                disp_pts.append((ddx, ddy))
                draw_crosshair(display, ddx, ddy, color, 10)
                label = f"P{idx+1} ({px},{py})"
                if pd:
                    label += f" {pd:.3f}m"
                draw_label(display, label, (ddx + 14, ddy - 6), fg=color)

            if len(disp_pts) == 2:
                cv2.line(display, disp_pts[0], disp_pts[1], (255, 255, 0), 2)
                mid = ((disp_pts[0][0] + disp_pts[1][0]) // 2,
                       (disp_pts[0][1] + disp_pts[1][1]) // 2)
                if measure_result is not None:
                    draw_label(display, f"3D dist = {measure_result:.4f} m",
                               (mid[0] - 80, mid[1] - 12),
                               fg=(255, 255, 0), bg=(60, 60, 0))
                else:
                    draw_label(display, "3D dist = N/A (no depth)",
                               (mid[0] - 80, mid[1] - 12),
                               fg=(0, 100, 255))

        cv2.imshow('RealSense', display)

        # ── Info window (separate, always on top) ─────────────────────────────
        if show_info_window:
            info_img = build_info_image(current_depth_frame_rs, current_color_frame_rs)
            cv2.namedWindow(INFO_WIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(INFO_WIN, 560, 700)
            cv2.imshow(INFO_WIN, info_img)
        else:
            try:
                cv2.destroyWindow(INFO_WIN)
            except Exception:
                pass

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
                zoom_level     = 1.0
                pan_offset     = [0.0, 0.0]
            print(f"Stream {'PAUSED' if paused else 'RESUMED'}")
        elif key == ord('i'):
            show_info_window = not show_info_window
        elif key == ord('+') or key == ord('='):
            zoom_level = min(ZOOM_MAX, zoom_level + ZOOM_STEP * 5)
            clamp_pan(frame_h, frame_w)
        elif key == ord('-'):
            zoom_level = max(ZOOM_MIN, zoom_level - ZOOM_STEP * 5)
            clamp_pan(frame_h, frame_w)
        elif key == ord('0'):
            zoom_level = 1.0
            pan_offset = [0.0, 0.0]
        elif key == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
