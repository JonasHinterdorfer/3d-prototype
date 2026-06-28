import pyrealsense2 as rs
import numpy as np
import math
import cv2
from collections import deque
from rembg import new_session, remove

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
CAMERA_HEIGHT_M  = 1.11
IMU_SAMPLES      = 50
ACCUMULATOR_SIZE = 60

session = new_session("isnet-general-use")


# ──────────────────────────────────────────────────────────────────────────────
# ROI box (drawn by user with mouse)
# ──────────────────────────────────────────────────────────────────────────────

class RoiBox:
    """
    Tracks a user-drawn rectangle.
    Draw by holding left mouse button; confirmed on release.
    """

    def __init__(self):
        self._start  : tuple[int, int] | None = None
        self._end    : tuple[int, int] | None = None
        self.drawing : bool = False
        self.rect    : tuple[int, int, int, int] | None = None  # (x1,y1,x2,y2) confirmed

    # ── mouse callback ────────────────────────────────────────────────────────

    def handle_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._start  = (x, y)
            self._end    = (x, y)
            self.drawing = True
            self.rect    = None          # clear previous box while drawing

        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self._end = (x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            self._end    = (x, y)
            self.drawing = False
            x1, y1 = self._start
            x2, y2 = self._end
            # normalise so top-left < bottom-right
            self.rect = (min(x1, x2), min(y1, y2),
                         max(x1, x2), max(y1, y2))

    # ── helpers ───────────────────────────────────────────────────────────────

    def in_progress_rect(self) -> tuple[int, int, int, int] | None:
        """Return the live (unconfirmed) rectangle while the user is drawing."""
        if self.drawing and self._start and self._end:
            x1, y1 = self._start
            x2, y2 = self._end
            return (min(x1, x2), min(y1, y2),
                    max(x1, x2), max(y1, y2))
        return None

    def crop(self, frame: np.ndarray) -> np.ndarray | None:
        """Return the sub-image defined by the confirmed rect, or None."""
        if self.rect is None:
            return None
        x1, y1, x2, y2 = self.rect
        cropped = frame[y1:y2, x1:x2]
        return cropped if cropped.size > 0 else None

    def is_confirmed(self) -> bool:
        return self.rect is not None and not self.drawing

    def reset(self):
        self._start  = None
        self._end    = None
        self.drawing = False
        self.rect    = None


# ──────────────────────────────────────────────────────────────────────────────
# Frame accumulator
# ──────────────────────────────────────────────────────────────────────────────

class FrameAccumulator:
    def __init__(self, window: int = ACCUMULATOR_SIZE):
        self.window    = window
        self._d_buf    = deque(maxlen=window)
        self._posy_buf = deque(maxlen=window)

    def push(self, d: float, posy: float) -> None:
        if d > 0:
            self._d_buf.append(d)
            self._posy_buf.append(posy)

    def ready(self) -> bool:
        return len(self._d_buf) >= self.window

    def average(self) -> tuple[float, float]:
        return float(np.mean(self._d_buf)), float(np.mean(self._posy_buf))

    def progress(self) -> tuple[int, int]:
        return len(self._d_buf), self.window

    def reset(self) -> None:
        self._d_buf.clear()
        self._posy_buf.clear()


# ──────────────────────────────────────────────────────────────────────────────
# Mask / segmentation helpers
# ──────────────────────────────────────────────────────────────────────────────

def calc_mask(frame: np.ndarray) -> np.ndarray:
    """Run rembg on the given frame (should be the ROI crop)."""
    return remove(
        frame,
        session=session,
        alpha_matting=True,
        alpha_matting_foreground_threshold=240,
        alpha_matting_background_threshold=10,
        alpha_matting_erode_size=15,
        only_mask=True,
    )


def binarize_mask(raw_mask: np.ndarray) -> np.ndarray:
    if len(raw_mask.shape) == 3:
        raw_mask = cv2.cvtColor(raw_mask, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(raw_mask, 10, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def get_largest_contour(binary_mask: np.ndarray):
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def get_topmost_point(binary_mask: np.ndarray) -> tuple[int, int] | None:
    """Topmost pixel in the (possibly cropped) mask coordinate space."""
    ys, xs = np.where(binary_mask > 0)
    if len(ys) == 0:
        return None
    top_idx = np.argmin(ys)
    return int(xs[top_idx]), int(ys[top_idx] + 5)


def offset_point(pt: tuple[int, int], roi_rect: tuple[int, int, int, int]) -> tuple[int, int]:
    """Translate a point from ROI-local coords back to full-frame coords."""
    return (pt[0] + roi_rect[0], pt[1] + roi_rect[1])


def offset_contour(contour, roi_rect: tuple[int, int, int, int]):
    """Translate contour points from ROI-local coords to full-frame coords."""
    offset = np.array([roi_rect[0], roi_rect[1]])
    return contour + offset


# ──────────────────────────────────────────────────────────────────────────────
# Height calculation helpers
# ──────────────────────────────────────────────────────────────────────────────

def calc_height(camera_height_m: float, posy: float, d: float, roll_rad: float) -> float | None:
    inner = d ** 2 - posy ** 2
    if inner < 0:
        return None
    return camera_height_m + posy * math.cos(roll_rad) - math.sin(roll_rad) * math.sqrt(inner)


def pixel_to_posy(py: int, cy: float, d: float, fy: float) -> float:
    return -((py - cy) * d / fy)


def measure_from_averages(
    avg_d: float,
    avg_posy: float,
    camera_height_m: float,
    roll_rad: float,
    topmost_px: tuple[int, int],
) -> dict | None:
    height = calc_height(camera_height_m, avg_posy, avg_d, roll_rad)
    if height is None:
        return None
    return {"px": topmost_px[0], "py": topmost_px[1],
            "d": avg_d, "posy": avg_posy, "height_m": height}


# ──────────────────────────────────────────────────────────────────────────────
# IMU
# ──────────────────────────────────────────────────────────────────────────────

def get_roll_static(n_samples: int = IMU_SAMPLES) -> tuple[float, float]:
    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, 100)
    pipeline.start(config)
    samples = []
    try:
        while len(samples) < n_samples:
            for frame in pipeline.wait_for_frames():
                motion = frame.as_motion_frame()
                if motion and frame.get_profile().stream_type() == rs.stream.accel:
                    d = motion.get_motion_data()
                    samples.append((d.x, d.y, d.z))
    finally:
        pipeline.stop()

    ay = sum(s[1] for s in samples) / len(samples)
    az = sum(s[2] for s in samples) / len(samples)
    roll_raw = math.degrees(math.atan2(ay, az))
    roll_rad = math.radians(roll_raw + 90.0) * -1
    return roll_rad, roll_raw


# ──────────────────────────────────────────────────────────────────────────────
# Overlay drawing
# ──────────────────────────────────────────────────────────────────────────────

def draw_overlay(
    frame: np.ndarray,
    roi_box: RoiBox,
    contour,
    topmost_px: tuple[int, int] | None,
    measurement: dict | None,
    accumulator: FrameAccumulator,
    cy: float,
    roll_raw: float,
    roll_rad: float,
    collecting: bool,
    box_mode: bool,
) -> np.ndarray:
    display  = frame.copy()
    h_img, w_img = display.shape[:2]

    # optical centre line
    cv2.line(display, (0, int(cy)), (w_img, int(cy)), (100, 100, 100), 1)
    cv2.putText(display, "cy", (5, int(cy) - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

    # ── ROI rectangle ─────────────────────────────────────────────────────────
    live_rect = roi_box.in_progress_rect()
    if live_rect:
        # yellow dashed while drawing
        x1, y1, x2, y2 = live_rect
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 220, 255), 1)
    elif roi_box.is_confirmed():
        x1, y1, x2, y2 = roi_box.rect
        color = (0, 165, 255) if box_mode else (180, 180, 180)
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        label = "ROI (active)" if box_mode else "ROI"
        cv2.putText(display, label, (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    # segmentation contour (already in full-frame coords)
    if contour is not None:
        cv2.drawContours(display, [contour], -1, (0, 0, 255), 1)

    # topmost point marker
    if topmost_px is not None:
        cv2.circle(display, topmost_px, 8, (0, 255, 255), 2)
        cv2.circle(display, topmost_px, 2, (0, 255, 255), -1)
        cv2.line(display, (topmost_px[0], int(cy)), topmost_px, (0, 200, 255), 1)

    # collection progress bar
    if collecting:
        collected, needed = accumulator.progress()
        bar_w = int((collected / needed) * 300)
        cv2.rectangle(display, (10, h_img - 60), (310, h_img - 45), (50, 50, 50), -1)
        cv2.rectangle(display, (10, h_img - 60), (10 + bar_w, h_img - 45), (0, 200, 255), -1)
        cv2.putText(display, f"Sampling {collected}/{needed}",
                    (10, h_img - 64), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)

    # measurement result bar
    if measurement is not None:
        text = (f"Top ({measurement['px']},{measurement['py']})  |  "
                f"avg d={measurement['d']:.3f}m  |  "
                f"avg posy={measurement['posy']:.3f}m  |  "
                f"h={measurement['height_m']:.3f}m")
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(display, (8, h_img - 36), (16 + tw, h_img - 10), (0, 0, 0), -1)
        cv2.putText(display, text, (12, h_img - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 1, cv2.LINE_AA)

    # info bar
    mode_str = "  [B to draw ROI box]" if not roi_box.is_confirmed() else ""
    info = (f"Roll: {roll_raw:.1f}°   a: {math.degrees(roll_rad):.1f}°   "
            f"he: {CAMERA_HEIGHT_M:.2f}m{mode_str}")
    cv2.putText(display, info, (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    return display


# ──────────────────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────────────────

def main():
    WINDOW = ("RealSense Height  |  "
              "B = draw ROI box  |  SPACE = measure  |  "
              "C = clear box  |  R = recalibrate  |  Q = quit")

    print("Measuring roll angle (IMU)…")
    roll_rad, roll_raw = get_roll_static()
    print(f"  Roll (raw): {roll_raw:.2f}°  →  a = {math.degrees(roll_rad):.2f}°")

    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_stream(rs.stream.depth, 1280, 720,  rs.format.z16,  30)
    config.enable_stream(rs.stream.color, 1280, 800, rs.format.bgr8, 30)
    align = rs.align(rs.stream.color)
    pipeline.start(config)

    roi_box     = RoiBox()
    accumulator = FrameAccumulator(ACCUMULATOR_SIZE)
    box_mode    = False    # True = mouse draws box, False = normal view
    collecting  = False
    contour     = None
    topmost_px  = None     # always in full-frame coords
    measurement = None

    current_color_frame = None
    current_depth_frame = None
    current_intrin      = None

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, roi_box.handle_mouse)

    try:
        while True:
            # ── grab frame ────────────────────────────────────────────────────
            frames  = pipeline.wait_for_frames()
            aligned = align.process(frames)
            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            current_color_frame = np.asanyarray(color_frame.get_data())
            current_depth_frame = depth_frame
            current_intrin      = depth_frame.profile.as_video_stream_profile().intrinsics
            cy = current_intrin.ppy

            # ── accumulate samples ────────────────────────────────────────────
            if collecting and topmost_px is not None:
                px, py = topmost_px
                d = current_depth_frame.get_distance(px, py)
                if d > 0:
                    posy = pixel_to_posy(py, cy, d, current_intrin.fy)
                    accumulator.push(d, posy)

                if accumulator.ready():
                    avg_d, avg_posy = accumulator.average()
                    measurement = measure_from_averages(
                        avg_d, avg_posy, CAMERA_HEIGHT_M, roll_rad, topmost_px
                    )
                    collecting = False
                    if measurement:
                        print(f"  [avg {ACCUMULATOR_SIZE} frames] "
                              f"h={measurement['height_m']:.3f} m  "
                              f"d={measurement['d']:.3f} m  "
                              f"posy={measurement['posy']:.3f} m")
                    else:
                        print("  Invalid geometry after averaging.")

            # ── draw & display ────────────────────────────────────────────────
            display = draw_overlay(
                current_color_frame, roi_box, contour, topmost_px,
                measurement, accumulator, cy, roll_raw, roll_rad,
                collecting, box_mode,
            )
            if box_mode:
                cv2.putText(display, "BOX MODE — draw rectangle with left mouse button",
                            (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            cv2.imshow(WINDOW, display)

            # ── key handling ──────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break

            elif key == ord('b'):
                # Toggle box-draw mode; reset any previous box
                box_mode = not box_mode
                if box_mode:
                    roi_box.reset()
                    contour    = None
                    topmost_px = None
                    measurement = None
                    collecting  = False
                    accumulator.reset()
                    print("BOX MODE on — draw a rectangle around the object.")
                else:
                    print("BOX MODE off.")

            elif key == ord('c'):
                roi_box.reset()
                contour    = None
                topmost_px = None
                measurement = None
                collecting  = False
                accumulator.reset()
                print("ROI box cleared.")

            elif key == ord(' '):
                if not collecting:
                    # Determine which frame region to send to rembg
                    crop_frame = roi_box.crop(current_color_frame)
                    use_roi    = crop_frame is not None

                    if use_roi:
                        print(f"Computing mask on ROI {roi_box.rect}…")
                        source_frame = crop_frame
                    else:
                        print("No ROI box – computing mask on full frame…")
                        source_frame = current_color_frame

                    raw_mask   = calc_mask(source_frame)
                    binary     = binarize_mask(raw_mask)
                    contour    = get_largest_contour(binary)
                    topmost_local = get_topmost_point(binary)

                    if topmost_local is not None:
                        # Map coordinates back to full frame if we used a crop
                        if use_roi:
                            topmost_px = offset_point(topmost_local, roi_box.rect)
                            if contour is not None:
                                contour = offset_contour(contour, roi_box.rect)
                        else:
                            topmost_px = topmost_local

                        accumulator.reset()
                        measurement = None
                        collecting  = True
                        box_mode    = False   # leave draw mode once measurement starts
                        print(f"  Topmost pixel (full frame): {topmost_px} "
                              f"— collecting {ACCUMULATOR_SIZE} frames…")
                    else:
                        print("  Mask empty – no object detected.")
                else:
                    collecting = False
                    accumulator.reset()
                    print("  Collection cancelled.")

            elif key == ord('r'):
                print("Re-measuring roll angle…")
                roll_rad, roll_raw = get_roll_static()
                print(f"  Roll: {roll_raw:.2f}°  →  a = {math.degrees(roll_rad):.2f}°")
                collecting  = False
                measurement = None
                contour     = None
                topmost_px  = None
                accumulator.reset()

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()