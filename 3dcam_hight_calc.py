from time import sleep
import pyrealsense2 as rs
import numpy as np
import math
import cv2

# ── IMU: Roll-Winkel bestimmen ─────────────────────────────────────────────────

def get_roll_static(n_samples: int = 50) -> float:
    """
    Mittelt n_samples Akzelerometer-Frames und gibt den Roll-Winkel zurück.
    a=0 entspricht Roll=-90° (Kamera auf Stativ, normal ausgerichtet).
    """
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
    # a=0 wenn Roll=-90° → a = roll_raw + 90°
    a = math.radians(roll_raw + 90.0)
    return a, roll_raw


# ── Höhenformel ────────────────────────────────────────────────────────────────

def calc_height(he: float, posy: float, d: float, a: float) -> float:
    """
    h = he + posy * cos(a) - sin(a) * sqrt(d^2 - posy^2)
    he   : Kamerahöhe über Boden [m]
    posy : relative Y-Koordinate des Punktes im Kamerabild [m]
    d    : Distanz zum Punkt (aus librealsense get_distance) [m]
    a    : Roll-Winkel [rad], a=0 bei horizontaler Kamera
    """
    inner = d ** 2 - posy ** 2
    if inner < 0:
        return None
    return he + posy * math.cos(a) - math.sin(a) * math.sqrt(inner)


# ── Hauptprogramm ──────────────────────────────────────────────────────────────

def main():
    # Kamerahöhe über Boden (anpassen!)
    CAMERA_HEIGHT_M = 1.11

    print("Messe Roll-Winkel (IMU)...")
    a, roll_raw = get_roll_static(50)
    print(f"  Roll (raw): {roll_raw:.2f}°  →  a = {math.degrees(a):.2f}°")

    # RealSense Depth + Color Stream starten
    pipeline = rs.pipeline()
    config = rs.config()

    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 1280, 800, rs.format.bgr8, 30)
    profile = pipeline.start(config)

    # Align depth to color
    align = rs.align(rs.stream.color)

    # Intrinsics für posy-Berechnung
    depth_sensor = profile.get_device().first_depth_sensor()

    # State
    selected_point = None
    result_text = ""
    WINDOW = "RealSense Höhenmessung  |  Linksklick = Punkt wählen  |  Q = Beenden"

    def mouse_callback(event, x, y, flags, param):
        nonlocal selected_point, result_text
        if event == cv2.EVENT_LBUTTONDOWN:
            selected_point = (x, y)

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
            cy = depth_intrin.ppy  # optischer Mittelpunkt Y in Pixel

            if selected_point is not None:
                px, py = selected_point
                if 0 <= px < w_img and 0 <= py < h_img:
                    d = depth_frame.get_distance(px, py)

                    if d > 0:
                        # posy: Abstand vom optischen Zentrum in Metern
                        fy = depth_intrin.fy
                        posy = (py - cy) * d / fy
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
                            result_text = f"Punkt ({px},{py})  |  Ungültige Geometrie (d < posy)"
                    else:
                        result_text = f"Punkt ({px},{py})  |  Keine Tiefeninfo (d=0)"

            # ── Anzeige ────────────────────────────────────────────────────────

            display = color_img.copy()

            # Optisches Zentrum (Y-Achse Referenz)
            cv2.line(display, (0, int(cy)), (w_img, int(cy)), (100, 100, 100), 1)
            cv2.putText(display, "cy", (5, int(cy) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

            # Gewählter Punkt
            if selected_point is not None:
                cv2.circle(display, selected_point, 8, (0, 255, 0), 2)
                cv2.circle(display, selected_point, 2, (0, 255, 0), -1)
                # Linie zum optischen Zentrum (Y-Abstand visualisieren)
                cv2.line(display, (selected_point[0], int(cy)),
                         selected_point, (0, 200, 255), 1)

            # Ergebnistext (Hintergrund)
            if result_text:
                (tw, th), _ = cv2.getTextSize(result_text,
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(display, (8, h_img - 36),
                              (16 + tw, h_img - 10), (0, 0, 0), -1)
                cv2.putText(display, result_text,
                            (12, h_img - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 255, 100), 1, cv2.LINE_AA)

            # Roll + a Info oben links
            info = (f"Roll: {roll_raw:.1f}°   a: {math.degrees(a):.1f}°   "
                    f"he: {CAMERA_HEIGHT_M:.2f}m")
            cv2.putText(display, info, (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

            cv2.imshow(WINDOW, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            # R = Roll neu messen
            if key == ord('r'):
                print("Messe Roll-Winkel neu...")
                a, roll_raw = get_roll_static(50)
                print(f"  Roll: {roll_raw:.2f}°  →  a = {math.degrees(a):.2f}°")
                selected_point = None
                result_text = ""

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()