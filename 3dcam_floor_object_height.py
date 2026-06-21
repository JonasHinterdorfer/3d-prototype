#!/usr/bin/env python3
"""
RealSense live viewer with background-removal object detection,
automatic floor-plane estimation, and object-height measurement.

Combines the segmentation pipeline from 3dcam_rembg.py with the live
OpenCV viewer pattern from opencv_viewer_example.py.

Controls:
    p  - pause / resume stream
    q  - quit
"""

from __future__ import annotations

import threading
from queue import Empty, Queue

import cv2
import numpy as np
import pyrealsense2 as rs
from rembg import remove

# ── Camera configuration ─────────────────────────────────────────────────────
DEPTH_WIDTH, DEPTH_HEIGHT, DEPTH_FPS = 1280, 720, 30
COLOR_WIDTH, COLOR_HEIGHT, COLOR_FPS = 1280, 800, 30

# ── Segmentation / background removal ────────────────────────────────────────
OBJECT_MIN_AREA = 500            # discard tiny noisy blobs
TOP_POINT_MAX_DEPTH = 3.0        # metres

# ── Floor-plane estimation ───────────────────────────────────────────────────
# Used only in paused (measurement) mode, so accuracy is preferred over speed.
FLOOR_SAMPLE_STRIDE = 2          # fine subsample of background pixels
FLOOR_INLIER_THRESHOLD = 0.015   # tight inlier threshold for a crisp plane
RANSAC_ITERATIONS = 500          # many RANSAC samples for robustness
MIN_FLOOR_INLIERS = 200
MIN_FLOOR_SAMPLES = 200
FLOOR_BOTTOM_FRACTION = 0.20     # sample only the bottom 20% of the frame
FLOOR_SEARCH_FRACTION = 0.30     # visible floor is expected in the bottom 30%

# ── Visualization ────────────────────────────────────────────────────────────
FLOOR_OVERLAY_ALPHA = 0.4
FLOOR_COLOR = (255, 0, 0)            # BGR blue
OBJECT_CONTOUR_COLOR = (0, 0, 255)   # BGR red
TOP_POINT_COLOR = (0, 255, 255)      # BGR yellow
HEIGHT_LINE_COLOR = (0, 0, 255)      # BGR red
NORMAL_ARROW_COLOR = (0, 255, 0)     # BGR green

# ── Top-point refinement ─────────────────────────────────────────────────────
TOP_POINT_REFINE = True              # average x on the topmost row


# ═════════════════════════════════════════════════════════════════════════════
# Pipeline setup
# ═════════════════════════════════════════════════════════════════════════════
def setup_pipeline() -> tuple[rs.pipeline, rs.pipeline_profile, rs.device]:
    pipeline = rs.pipeline()
    config = rs.config()

    pipeline_wrapper = rs.pipeline_wrapper(pipeline)
    pipeline_profile = config.resolve(pipeline_wrapper)
    device = pipeline_profile.get_device()

    found_rgb = False
    for s in device.sensors:
        if s.get_info(rs.camera_info.name) == "RGB Camera":
            found_rgb = True
            break
    if not found_rgb:
        print("This demo requires a Depth camera with a Color sensor")
        raise SystemExit(0)

    config.enable_stream(rs.stream.depth, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.z16, DEPTH_FPS)
    config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, COLOR_FPS)

    profile = pipeline.start(config)
    return pipeline, profile, device


# ═════════════════════════════════════════════════════════════════════════════
# Background removal (adapted from 3dcam_rembg.py)
# ═════════════════════════════════════════════════════════════════════════════
def calc_mask(frame: np.ndarray) -> np.ndarray | None:
    """Return a binary mask where the foreground object is 255."""
    try:
        mask = remove(frame, only_mask=True)
    except Exception as exc:
        print(f"[rembg] segmentation failed: {exc}")
        return None

    if mask is None:
        return None

    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def mask_worker(
    frame_queue: Queue[np.ndarray | None],
    mask_queue: Queue[np.ndarray | None],
    stop_event: threading.Event,
) -> None:
    """Continuously segment the latest frame in a background thread."""
    while not stop_event.is_set():
        try:
            frame = frame_queue.get(timeout=0.05)
        except Empty:
            continue

        if frame is None:
            continue

        mask = calc_mask(frame)

        # Keep only the most recent mask (drop stale ones).
        try:
            mask_queue.get_nowait()
        except Empty:
            pass
        if mask is not None:
            mask_queue.put(mask)


# ═════════════════════════════════════════════════════════════════════════════
# 3D geometry helpers
# ═════════════════════════════════════════════════════════════════════════════
def deproject_pixel(
    intrin: rs.intrinsics, x: int, y: int, depth_m: float
) -> np.ndarray:
    """Map a single pixel to a 3D point using camera intrinsics."""
    pt = rs.rs2_deproject_pixel_to_point(intrin, [float(x), float(y)], float(depth_m))
    return np.asarray(pt, dtype=np.float32)


def project_point(intrin: rs.intrinsics, pt: np.ndarray) -> tuple[int, int]:
    """Map a 3D point back to image pixels."""
    px, py = rs.rs2_project_point_to_pixel(intrin, [float(pt[0]), float(pt[1]), float(pt[2])])
    return int(round(px)), int(round(py))


def fit_plane_least_squares(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Fit a plane ax+by+cz+d=0 to 3D points using total least squares (SVD)."""
    if len(points) < 3:
        return None
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1, :]
    norm = float(np.linalg.norm(normal))
    if norm < 1e-6:
        return None
    normal = (normal / norm).astype(np.float32)
    d = -float(np.dot(normal, centroid))
    return normal, d


def fit_plane_ransac(
    points: np.ndarray,
    iterations: int = RANSAC_ITERATIONS,
    threshold: float = FLOOR_INLIER_THRESHOLD,
) -> tuple[np.ndarray, float] | None:
    """Robust plane fit; refines the best sample with least squares on inliers."""
    n = len(points)
    if n < 3:
        return None

    best_inliers = None
    best_normal = None
    best_d = None

    rng = np.random.default_rng()

    for _ in range(iterations):
        idx = rng.choice(n, 3, replace=False)
        p1, p2, p3 = points[idx]

        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)
        norm_len = float(np.linalg.norm(normal))
        if norm_len < 1e-6:
            continue

        normal = normal / norm_len
        d = -float(np.dot(normal, p1))
        distances = np.abs(points @ normal + d)
        inliers = distances < threshold

        if np.sum(inliers) < MIN_FLOOR_INLIERS:
            continue
        if best_inliers is None or np.sum(inliers) > np.sum(best_inliers):
            best_inliers = inliers
            best_normal = normal
            best_d = d

    if best_inliers is None:
        # No good consensus sample found; fall back to all points.
        return fit_plane_least_squares(points)

    return fit_plane_least_squares(points[best_inliers])


def signed_point_plane_distance(
    point: np.ndarray, normal: np.ndarray, d: float
) -> float:
    return float(np.dot(normal, point) + d)


# ═════════════════════════════════════════════════════════════════════════════
# Object & floor detection
# ═════════════════════════════════════════════════════════════════════════════
def sample_floor_points(
    depth_m: np.ndarray,
    object_mask: np.ndarray | None,
    intrin: rs.intrinsics,
) -> np.ndarray | None:
    """
    Sample 3D points from the bottom of the frame, outside the object mask.
    Restricting to the bottom band strongly reduces contamination from walls
    and other background surfaces, giving a true floor plane.
    Returns an Nx3 array of floor candidate points or None if too few.
    """
    h, w = depth_m.shape

    bg_mask = np.ones((h, w), dtype=bool)
    if object_mask is not None and object_mask.shape == (h, w):
        # Erosion keeps samples away from the object silhouette.
        kernel = np.ones((3, 3), np.uint8)
        clean_object = cv2.erode(object_mask, kernel, iterations=2)
        bg_mask &= clean_object == 0

    # Restrict to the bottom fraction where the actual floor is visible.
    lower = np.zeros((h, w), dtype=bool)
    lower[int(h * (1 - FLOOR_BOTTOM_FRACTION)) :, :] = True
    bg_mask &= lower

    valid = bg_mask & (depth_m > 0)
    ys, xs = np.where(valid)
    ys = ys[::FLOOR_SAMPLE_STRIDE]
    xs = xs[::FLOOR_SAMPLE_STRIDE]

    if len(xs) < MIN_FLOOR_SAMPLES:
        return None

    zs = depth_m[ys, xs].astype(np.float32)
    us = xs.astype(np.float32)
    vs = ys.astype(np.float32)

    pts = np.empty((len(zs), 3), dtype=np.float32)
    pts[:, 0] = (us - intrin.ppx) * zs / intrin.fx
    pts[:, 1] = (vs - intrin.ppy) * zs / intrin.fy
    pts[:, 2] = zs
    return pts


def get_largest_object_mask(
    object_mask: np.ndarray | None,
    target_shape: tuple[int, ...],
) -> np.ndarray | None:
    """Return a clean binary mask containing only the largest foreground blob."""
    if object_mask is None or object_mask.shape != target_shape:
        return None

    _, binary = cv2.threshold(object_mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < OBJECT_MIN_AREA:
        return None

    obj_mask = np.zeros_like(binary)
    cv2.drawContours(obj_mask, [largest], -1, 255, -1)
    return obj_mask


def find_object_top_pixel(
    depth_m: np.ndarray,
    object_mask: np.ndarray | None,
    intrin: rs.intrinsics,
) -> tuple[tuple[int, int], np.ndarray] | None:
    """
    Find the highest (smallest y) pixel of the largest detected object
    that has a valid depth value, and return its 2D coordinate and 3D point.

    When TOP_POINT_REFINE is enabled, the topmost row of object pixels is
    averaged horizontally to obtain a sub-pixel x coordinate for a more
    stable apex point.
    """
    obj_mask = get_largest_object_mask(object_mask, depth_m.shape)
    if obj_mask is None:
        return None

    ys, xs = np.where(obj_mask == 255)
    if len(ys) == 0:
        return None

    top_y = int(np.min(ys))
    if TOP_POINT_REFINE:
        top_xs = xs[ys == top_y]
        if len(top_xs) == 0:
            return None
        # Sub-pixel x as the mean of the topmost row.
        refined_x = float(np.mean(top_xs))
        x = int(round(refined_x))
        x = max(0, min(x, depth_m.shape[1] - 1))
        # If the refined pixel has no depth, search neighbours on the same row.
        z = depth_m[top_y, x]
        if not (0 < z < TOP_POINT_MAX_DEPTH):
            for dx in range(-1, 2):
                nx = max(0, min(x + dx, depth_m.shape[1] - 1))
                z = depth_m[top_y, nx]
                if 0 < z < TOP_POINT_MAX_DEPTH:
                    x = nx
                    break
            else:
                return None
        y = top_y
    else:
        order = np.argsort(ys)
        for idx in order:
            y, x = int(ys[idx]), int(xs[idx])
            z = depth_m[y, x]
            if 0 < z < TOP_POINT_MAX_DEPTH:
                break
        else:
            return None

    pt3d = deproject_pixel(intrin, x, y, z)
    return (x, y), pt3d


def build_floor_inlier_mask(
    depth_m: np.ndarray,
    object_mask: np.ndarray | None,
    normal: np.ndarray,
    d: float,
    intrin: rs.intrinsics,
    stride: int = 4,
) -> np.ndarray:
    """
    Build a full-resolution binary mask of pixels that belong to the floor plane.
    Computed on a grid for speed and upsampled with nearest-neighbour.
    """
    h, w = depth_m.shape

    bg_mask = np.ones((h, w), dtype=bool)
    if object_mask is not None and object_mask.shape == (h, w):
        bg_mask &= object_mask == 0

    ys_grid, xs_grid = np.mgrid[0:h:stride, 0:w:stride]
    zs_grid = depth_m[ys_grid, xs_grid]
    valid_grid = bg_mask[ys_grid, xs_grid] & (zs_grid > 0)

    xs_v = xs_grid[valid_grid].astype(np.float32)
    ys_v = ys_grid[valid_grid].astype(np.float32)
    zs_v = zs_grid[valid_grid].astype(np.float32)

    pts = np.stack(
        [
            (xs_v - intrin.ppx) * zs_v / intrin.fx,
            (ys_v - intrin.ppy) * zs_v / intrin.fy,
            zs_v,
        ],
        axis=1,
    )
    distances = np.abs(pts @ normal + d)
    inliers = distances < FLOOR_INLIER_THRESHOLD

    small_h, small_w = ys_grid.shape
    inlier_small = np.zeros((small_h, small_w), dtype=np.uint8)
    inlier_small[valid_grid] = (inliers * 255).astype(np.uint8)

    return cv2.resize(inlier_small, (w, h), interpolation=cv2.INTER_NEAREST)


def find_visible_floor_base(
    top_xy: tuple[int, int],
    floor_mask: np.ndarray,
    fallback_xy: tuple[int, int],
) -> tuple[int, int]:
    """
    Find the visible floor pixel directly below the top point (same image column).

    Searches downward from the top point within the bottom floor-search band
    for a pixel classified as a floor inlier.  This acknowledges the camera
    perspective: the floor point that appears directly under the object apex
    is the one used for the visual height line.
    """
    h, w = floor_mask.shape
    ux, uy = top_xy
    ux = max(0, min(ux, w - 1))

    floor_band_top = int(h * (1 - FLOOR_SEARCH_FRACTION))
    start_y = max(uy + 1, floor_band_top)
    end_y = h

    # First try the exact column.
    for y in range(start_y, end_y):
        if floor_mask[y, ux] > 0:
            return ux, y

    # Then search a few columns to the left/right for a contiguous floor pixel.
    for dx in range(1, 6):
        for sign in (-1, 1):
            x = ux + sign * dx
            if not (0 <= x < w):
                continue
            for y in range(start_y, end_y):
                if floor_mask[y, x] > 0:
                    return x, y

    return fallback_xy


# ═════════════════════════════════════════════════════════════════════════════
# Rendering
# ═════════════════════════════════════════════════════════════════════════════
def draw_overlays(
    display: np.ndarray,
    depth_m: np.ndarray,
    object_mask: np.ndarray | None,
    plane: tuple[np.ndarray, float] | None,
    top_result: tuple[tuple[int, int], np.ndarray] | None,
    intrin: rs.intrinsics,
) -> None:
    """Draw floor region, object contour, height line, top point and normal vector."""
    # Object contour (if any)
    obj_mask = get_largest_object_mask(object_mask, display.shape[:2])
    if obj_mask is not None:
        contours, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(display, contours, -1, OBJECT_CONTOUR_COLOR, 2)

    if plane is None:
        cv2.putText(
            display,
            "Floor plane not available",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )
        return

    normal, d = plane
    n_unit = normal / np.linalg.norm(normal)

    # 1. Semi-transparent floor region overlay (fine grid for precise edges)
    floor_mask = build_floor_inlier_mask(depth_m, object_mask, normal, d, intrin, stride=2)
    overlay = display.copy()
    overlay[floor_mask > 0] = FLOOR_COLOR
    cv2.addWeighted(overlay, FLOOR_OVERLAY_ALPHA, display, 1 - FLOOR_OVERLAY_ALPHA, 0, display)

    if top_result is None:
        cv2.putText(
            display,
            "No object detected",
            (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )
        return

    (ux, uy), top_3d = top_result
    signed_dist = signed_point_plane_distance(top_3d, n_unit, d)
    height_m = abs(signed_dist)

    # True perpendicular foot on the floor plane (used for the height value).
    base_3d = top_3d - signed_dist * n_unit
    base_px, base_py = project_point(intrin, base_3d)

    top_disp = (int(ux), int(uy))
    base_perp_disp = (int(base_px), int(base_py))

    # For the visual height line, use the floor pixel that appears directly
    # below the top point in the image (same column).  This respects the
    # camera perspective and keeps the measurement arrow on the visible floor.
    base_disp = find_visible_floor_base(top_disp, floor_mask, base_perp_disp)

    # 2. Height indicator: vertical arrowed line from visible floor base to top point
    cv2.arrowedLine(
        display,
        base_disp,
        top_disp,
        HEIGHT_LINE_COLOR,
        2,
        tipLength=0.15,
    )

    # 3. Top point marker
    cv2.circle(display, top_disp, 6, TOP_POINT_COLOR, -1)
    cv2.circle(display, top_disp, 10, TOP_POINT_COLOR, 2)
    cv2.drawMarker(
        display,
        top_disp,
        TOP_POINT_COLOR,
        cv2.MARKER_CROSS,
        markerSize=16,
        thickness=2,
    )

    # Height label
    label = f"Height: {height_m * 100:.1f} cm"
    label_x = min(top_disp[0] + 12, display.shape[1] - 180)
    label_y = max(top_disp[1], 20)
    cv2.putText(
        display,
        label,
        (label_x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        HEIGHT_LINE_COLOR,
        2,
    )

    # 4. Floor-normal arrow drawn from the visible floor base point.
    bx, by = base_disp
    if 0 <= by < depth_m.shape[0] and 0 <= bx < depth_m.shape[1]:
        base_depth = depth_m[by, bx]
        if base_depth > 0:
            visible_base_3d = deproject_pixel(intrin, bx, by, base_depth)
        else:
            visible_base_3d = base_3d
    else:
        visible_base_3d = base_3d

    normal_scale = 0.2  # metres
    normal_tip_3d = visible_base_3d + normal_scale * n_unit
    tip_px, tip_py = project_point(intrin, normal_tip_3d)
    cv2.arrowedLine(
        display,
        base_disp,
        (int(tip_px), int(tip_py)),
        NORMAL_ARROW_COLOR,
        2,
        tipLength=0.2,
    )

    # Normal vector read-out
    nx, ny, nz = n_unit
    cv2.putText(
        display,
        f"Floor normal: ({nx:.2f}, {ny:.2f}, {nz:.2f})",
        (10, display.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        NORMAL_ARROW_COLOR,
        1,
    )


# ═════════════════════════════════════════════════════════════════════════════
# Main loop
# ═════════════════════════════════════════════════════════════════════════════
def clear_queues(frame_queue: Queue, mask_queue: Queue) -> None:
    """Drop stale items from the worker queues."""
    for q in (frame_queue, mask_queue):
        while True:
            try:
                q.get_nowait()
            except Empty:
                break


def main() -> None:
    pipeline, profile, device = setup_pipeline()
    depth_sensor = device.first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()

    align = rs.align(rs.stream.color)

    color_intrinsics: rs.intrinsics | None = None
    depth_intrinsics: rs.intrinsics | None = None

    # Queues for background-removal worker (size 1 => keep-latest policy).
    frame_queue: Queue[np.ndarray | None] = Queue(maxsize=1)
    mask_queue: Queue[np.ndarray | None] = Queue(maxsize=1)
    stop_worker = threading.Event()

    worker = threading.Thread(
        target=mask_worker,
        args=(frame_queue, mask_queue, stop_worker),
        daemon=True,
    )
    worker.start()

    paused = False
    needs_recompute = False
    processing = False

    current_color: np.ndarray | None = None
    current_depth_m: np.ndarray | None = None

    # Results computed only while paused.
    computed_mask: np.ndarray | None = None
    computed_plane: tuple[np.ndarray, float] | None = None
    computed_top: tuple[tuple[int, int], np.ndarray] | None = None

    try:
        cv2.namedWindow("RealSense", cv2.WINDOW_AUTOSIZE)

        while True:
            if not paused:
                frames = pipeline.wait_for_frames()
                aligned = align.process(frames)
                depth_frame = aligned.get_depth_frame()
                color_frame = aligned.get_color_frame()

                if not depth_frame or not color_frame:
                    continue

                if color_intrinsics is None:
                    color_intrinsics = (
                        color_frame.profile.as_video_stream_profile().intrinsics
                    )
                    depth_intrinsics = (
                        depth_frame.profile.as_video_stream_profile().intrinsics
                    )

                current_color = np.asanyarray(color_frame.get_data()).copy()
                depth_raw = np.asanyarray(depth_frame.get_data())
                current_depth_m = depth_raw.astype(np.float32) * depth_scale

            if current_color is None or current_depth_m is None or color_intrinsics is None:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            display = current_color.copy()

            if paused:
                # Trigger a high-precision calculation when pausing or on request.
                if needs_recompute and not processing:
                    clear_queues(frame_queue, mask_queue)
                    frame_queue.put(current_color.copy())
                    processing = True
                    needs_recompute = False
                    computed_mask = None
                    computed_plane = None
                    computed_top = None

                # Collect the mask produced by the background-removal worker.
                if processing:
                    try:
                        computed_mask = mask_queue.get_nowait()
                    except Empty:
                        pass
                    else:
                        # High-precision plane fit and top-point detection.
                        floor_pts = sample_floor_points(
                            current_depth_m, computed_mask, color_intrinsics
                        )
                        computed_plane = (
                            fit_plane_ransac(floor_pts)
                            if floor_pts is not None
                            else None
                        )
                        computed_top = find_object_top_pixel(
                            current_depth_m, computed_mask, color_intrinsics
                        )
                        processing = False

                draw_overlays(
                    display,
                    current_depth_m,
                    computed_mask,
                    computed_plane,
                    computed_top,
                    color_intrinsics,
                )

                if processing:
                    cv2.putText(
                        display,
                        "Computing high-precision measurement...",
                        (8, 48),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 165, 255),
                        2,
                    )

                status = "PAUSED | p=resume | c=recompute | q=quit"
                status_color = (0, 0, 255)
            else:
                status = "LIVE | p=pause/measure | q=quit"
                status_color = (0, 200, 0)

            cv2.putText(
                display,
                status,
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                status_color,
                2,
            )

            cv2.imshow("RealSense", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("p"):
                paused = not paused
                if paused:
                    needs_recompute = True
                    processing = False
                else:
                    # Returning to live mode: discard stale results.
                    computed_mask = None
                    computed_plane = None
                    computed_top = None
                    needs_recompute = False
                    processing = False
                    clear_queues(frame_queue, mask_queue)
                print(f"Stream {'PAUSED' if paused else 'RESUMED'}")
            elif key == ord("c") and paused:
                needs_recompute = True
                processing = False
                print("Recomputing measurement...")
            elif key == ord("q"):
                break

    finally:
        stop_worker.set()
        worker.join(timeout=1.0)
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
