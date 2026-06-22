from time import sleep
import pyrealsense2 as rs
import numpy as np
import math
import cv2

# ── IMU: Roll-Winkel bestimmen ─────────────────────────────────────────────────

def get_roll_static(n_samples: int = 50) -> float:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, 100)
    pipeline.start(config)
    samples = []
    try:
        while len(samples) < n_samples:
            frames = pipeline.wait_for_frames()
            for frame in frames:
                motion = frame.as_motion_frame()
                if not motion:
                    continue
                if frame.get_profile().stream_type() == rs.stream.accel:
                    d = motion.get_motion_data()
                    samples.append((d.x, d.y, d.z))
    finally:
        pipeline.stop()

    ax = sum(s[0] for s in samples) / len(samples)
    ay = sum(s[1] for s in samples) / len(samples)
    az = sum(s[2] for s in samples) / len(samples)

    roll_raw = math.degrees(math.atan2(ay, az))
    a = math.radians(roll_raw + 90.0) * -1
    return a, roll_raw


# ── Höhenformel ────────────────────────────────────────────────────────────────

def calc_height(he, posy, d, a):
    inner = d ** 2 - posy ** 2
    if inner < 0:
        return None
    return he + posy * math.cos(a) - math.sin(a) * math.sqrt(inner)


# ── Zoom-Hilfsfunktionen ───────────────────────────────────────────────────────

def apply_zoom(image, zoom_factor, zoom_center):
    """
    Cropped einen Bereich um zoom_center und skaliert ihn auf Originalgröße.
    zoom_factor: 1.0 = kein Zoom, 2.0 = 2x Zoom, etc.
    zoom_center: (cx, cy) in Pixelkoordinaten des Originalbildes
    Gibt zurück: (zoomed_image, crop_rect) wobei crop_rect = (x1,y1,x2,y2)
    """
    h, w = image.shape[:2]
    if zoom_factor <= 1.0:
        return image.copy(), (0, 0, w, h)

    crop_w = int(w / zoom_factor)
    crop_h = int(h / zoom_factor)

    cx, cy = zoom_center
    x1 = int(cx - crop_w / 2)
    y1 = int(cy - crop_h / 2)
    x1 = max(0, min(x1, w - crop_w))
    y1 = max(0, min(y1, h - crop_h))
    x2 = x1 + crop_w
    y2 = y1 + crop_h

    cropped = image[y1:y2, x1:x2]
    zoomed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    return zoomed, (x1, y1, x2, y2)


def screen_to_original(sx, sy, crop_rect, orig_size):
    """Rechnet Bildschirm-Koordinaten zurück in Original-Frame-Koordinaten."""
    x1, y1, x2, y2 = crop_rect
    ow, oh = orig_size
    dw = x2 - x1
    dh = y2 - y1
    ox = int(x1 + sx * dw / ow)
    oy = int(y1 + sy * dh / oh)
    return ox, oy


# ── Hauptprogramm ──────────────────────────────────────────────────────────────

def main():
    CAMERA_HEIGHT_M = 1.11  # ← Kamerahöhe über Boden in Metern anpassen!

    ZOOM_MIN = 1.0
    ZOOM_MAX = 8.0
    ZOOM_STEP = 0.25

    print("Messe Roll-Winkel (IMU)...")
    a, roll_raw = get_roll_static(50)
    print(f"  Roll (raw): {roll_raw:.2f}°  →  a = {math.degrees(a):.2f}°")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)

    # State
    selected_orig  = None   # Punkt in Originalkoordinaten
    result_text    = ""
    zoom_factor    = 1.0
    zoom_center    = [424, 240]  # Startmitte = Bildmitte
    crop_rect      = (0, 0, 848, 480)
    dragging       = False
    drag_start     = None
    drag_center_start = None

    WINDOW = "RealSense Höhenmessung | Scroll=Zoom | Rechtsklick+Drag=Pan | Linksklick=Messen | R=IMU | Q=Ende"

    def mouse_callback(event, x, y, flags, param):
        nonlocal selected_orig, result_text, zoom_factor, zoom_center
        nonlocal crop_rect, dragging, drag_start, drag_center_start

        if event == cv2.EVENT_LBUTTONDOWN:
            # Zurückrechnen in Originalkoordinaten
            ox, oy = screen_to_original(x, y, crop_rect, (848, 480))
            selected_orig = (ox, oy)

        elif event == cv2.EVENT_RBUTTONDOWN:
            dragging = True
            drag_start = (x, y)
            drag_center_start = list(zoom_center)

        elif event == cv2.EVENT_MOUSEMOVE and dragging:
            dx = x - drag_start[0]
            dy = y - drag_start[1]
            # Verschiebung in Originalkoordinaten skalieren
            scale = 1.0 / zoom_factor
            zoom_center[0] = int(drag_center_start[0] - dx / zoom_factor)
            zoom_center[1] = int(drag_center_start[1] - dy / zoom_factor)
            zoom_center[0] = max(0, min(zoom_center[0], 848))
            zoom_center[1] = max(0, min(zoom_center[1], 480))

        elif event == cv2.EVENT_RBUTTONUP:
            dragging = False

        elif event == cv2.EVENT_MOUSEWHEEL:
            # Scroll-Richtung: positiv = rein, negativ = raus
            if flags > 0:
                zoom_factor = min(zoom_factor + ZOOM_STEP, ZOOM_MAX)
            else:
                zoom_factor = max(zoom_factor - ZOOM_STEP, ZOOM_MIN)
            # Zoom-Zentrum auf Mausposition setzen
            ox, oy = screen_to_original(x, y, crop_rect, (848, 480))
            zoom_center[0] = ox
            zoom_center[1] = oy

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, mouse_callback)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)
            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_img = np.asanyarray(color_frame.get_data())
            depth_intrin = depth_frame.profile.as_video_stream_profile().intrinsics
            h_img, w_img = color_img.shape[:2]
            cy_opt = depth_intrin.ppy
            fy     = depth_intrin.fy

            # Höhe berechnen wenn Punkt gewählt
            if selected_orig is not None:
                px, py = selected_orig
                if 0 <= px < w_img and 0 <= py < h_img:
                    d = depth_frame.get_distance(px, py)
                    if d > 0:
                        posy = (py - cy_opt) * d / fy
                        posy = posy * -1
                        h = calc_height(CAMERA_HEIGHT_M, posy, d, a)
                        if h is not None:
                            result_text = (
                                f"Punkt ({px},{py})  |  "
                                f"d={d:.3f}m  |  "
                                f"posy={posy:.3f}m  |  "
                                f"h={h:.3f}m"
                            )
                        else:
                            result_text = f"Punkt ({px},{py})  |  Ungültige Geometrie"
                    else:
                        result_text = f"Punkt ({px},{py})  |  Keine Tiefeninfo (d=0)"

            # ── Zoom anwenden ──────────────────────────────────────────────────
            display, crop_rect = apply_zoom(color_img, zoom_factor, zoom_center)

            # ── Optische Mittellinie (cy) im gezoomten Bild ────────────────────
            # cy_opt in Screenkoordinaten umrechnen
            _, (x1, y1, x2, y2) = apply_zoom(color_img, zoom_factor, zoom_center)
            cy_screen = int((cy_opt - y1) * h_img / (y2 - y1))
            if 0 <= cy_screen < h_img:
                cv2.line(display, (0, cy_screen), (w_img, cy_screen),
                         (100, 100, 100), 1)
                cv2.putText(display, "cy", (5, cy_screen - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

            # ── Gewählter Punkt im gezoomten Bild ─────────────────────────────
            if selected_orig is not None:
                ox, oy = selected_orig
                sx = int((ox - crop_rect[0]) * w_img / (crop_rect[2] - crop_rect[0]))
                sy = int((oy - crop_rect[1]) * h_img / (crop_rect[3] - crop_rect[1]))
                cv2.circle(display, (sx, sy), 8, (0, 255, 0), 2)
                cv2.circle(display, (sx, sy), 2, (0, 255, 0), -1)
                cv2.line(display, (sx, cy_screen), (sx, sy), (0, 200, 255), 1)

            # ── Zoom-Indikator (Mini-Rahmen oben rechts) ───────────────────────
            mini_w, mini_h = 120, 68
            mini = cv2.resize(color_img, (mini_w, mini_h))
            # Crop-Rechteck auf Mini skalieren
            mx1 = int(crop_rect[0] * mini_w / w_img)
            my1 = int(crop_rect[1] * mini_h / h_img)
            mx2 = int(crop_rect[2] * mini_w / w_img)
            my2 = int(crop_rect[3] * mini_h / h_img)
            cv2.rectangle(mini, (mx1, my1), (mx2, my2), (0, 255, 255), 1)
            ox_mini = w_img - mini_w - 10
            oy_mini = 10
            display[oy_mini:oy_mini+mini_h, ox_mini:ox_mini+mini_w] = mini
            cv2.rectangle(display, (ox_mini, oy_mini),
                          (ox_mini+mini_w, oy_mini+mini_h), (0, 255, 255), 1)

            # ── Zoom-Level Text ────────────────────────────────────────────────
            zoom_label = f"Zoom: {zoom_factor:.1f}x"
            cv2.putText(display, zoom_label, (ox_mini, oy_mini + mini_h + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

            # ── IMU-Info oben links ────────────────────────────────────────────
            info = (f"Roll: {roll_raw:.1f}°   a: {math.degrees(a):.1f}°   "
                    f"he: {CAMERA_HEIGHT_M:.2f}m")
            cv2.putText(display, info, (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

            # ── Ergebnis unten ─────────────────────────────────────────────────
            if result_text:
                (tw, th), _ = cv2.getTextSize(result_text,
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(display, (8, h_img - 36),
                              (16 + tw, h_img - 10), (0, 0, 0), -1)
                cv2.putText(display, result_text, (12, h_img - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 255, 100), 1, cv2.LINE_AA)

            cv2.imshow(WINDOW, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('r'):
                print("Messe Roll-Winkel neu...")
                a, roll_raw = get_roll_static(50)
                print(f"  Roll: {roll_raw:.2f}°  →  a = {math.degrees(a):.2f}°")
                selected_orig = None
                result_text = ""
            elif key == ord('+') or key == ord('='):
                zoom_factor = min(zoom_factor + ZOOM_STEP, ZOOM_MAX)
            elif key == ord('-'):
                zoom_factor = max(zoom_factor - ZOOM_STEP, ZOOM_MIN)
            elif key == ord('0'):
                zoom_factor = 1.0
                zoom_center = [424, 240]

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
