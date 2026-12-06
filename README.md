# 3D Prototype

> **Status: first prototype.** This repository is experimental. Scripts, file
> names and behaviour may change without notice. The first release is planned
> for **30 December 2026**.

Python experiments for measuring objects with an Intel RealSense depth camera
(developed with a D456). The scripts combine the depth and color streams with
background removal ([rembg](https://github.com/danielgatis/rembg)) and OpenCV to
find an object in the frame and estimate its height above the floor.

## Scripts

| Script | What it does |
| --- | --- |
| `3dcam_floor_object_height.py` | Main prototype. Live viewer that segments the object with rembg, fits the floor plane with RANSAC and shows the object's height above it. |
| `3dcam_hight_calc.py` | Height estimate from the camera's mounting height (`CAMERA_HEIGHT_M`, default 1.11 m) and the IMU roll angle. You can draw a region of interest around the object. |
| `3dcam_depth_object_recog.py` | Foreground segmentation using depth as the main cue, refined with GrabCut on the color image. |
| `3dcam_rembg.py` | Foreground segmentation with rembg on the color image only. |
| `ply_depth_object_recog.py` | Same depth + GrabCut segmentation, but on a recorded `.ply` point cloud instead of a live camera. |
| `opencv_viewer_example.py` | General RealSense viewer: click a pixel for depth and XYZ, measure the 3D distance between two clicks, zoom and pan. |
| `rs-imu-calibration.py` | IMU (accelerometer/gyro) calibration tool for RealSense cameras. Run with `-h` for options. |
| `rembgTest.py` | Small rembg test on `images/2d/room.png`. |

Sample data lives in `images/` (2D photos and `.ply` point clouds of chairs).
Masks computed by the scripts are saved to `output/`.

## Requirements

- An Intel RealSense depth camera with an RGB sensor and IMU (tested with a D456),
  connected over USB 3
- Python 3.13
- Python packages: `pyrealsense2`, `numpy`, `opencv` (with GUI support), `rembg`,
  `pillow`, and `open3d` (only for `ply_depth_object_recog.py`)

## Setup

### With Nix (recommended)

The repository has a Nix flake that provides Python, OpenCV with GTK, librealsense
and the native libraries the camera needs.

```sh
nix develop          # or: direnv allow
```

The shell creates and activates a `.venv` that can see the Nix-provided packages.
Then install the packages Nix does not provide:

```sh
pip uninstall -y opencv-python opencv-python-headless   # keep the Nix OpenCV
pip install pyrealsense2 rembg pillow open3d
```

### Without Nix

Install [librealsense](https://github.com/IntelRealSense/librealsense) for your
platform, then:

```sh
python -m venv .venv
source .venv/bin/activate
pip install pyrealsense2 numpy opencv-python rembg pillow open3d
```

On first use, rembg downloads its segmentation model (`isnet-general-use`), which
needs an internet connection.

## Usage

Plug in the camera, then run a script from the repository root:

```sh
python 3dcam_floor_object_height.py
```

### Keyboard controls

**`3dcam_floor_object_height.py`**

| Key | Action |
| --- | --- |
| `p` | Pause the stream and measure the object height |
| `c` | Recompute the measurement (while paused) |
| `q` | Quit |

**`3dcam_hight_calc.py`**

Set `CAMERA_HEIGHT_M` at the top of the file to the camera's height above the
floor before you start. The script reads the roll angle from the IMU at startup.

| Key | Action |
| --- | --- |
| `b` | Toggle box mode, then drag with the left mouse button to draw a region of interest |
| `Space` | Start measuring (averages over 60 frames); press again to cancel |
| `c` | Clear the box and measurement |
| `r` | Re-measure the IMU roll angle |
| `q` / `Esc` | Quit |

**`3dcam_rembg.py` and `3dcam_depth_object_recog.py`**

| Key | Action |
| --- | --- |
| `p` | Pause and compute the object mask |
| `q` | Quit |

**`opencv_viewer_example.py`**

| Input | Action |
| --- | --- |
| Click | Show depth and XYZ of a pixel |
| Two clicks | Measure the 3D distance between the points |
| Mouse wheel / drag | Zoom / pan |
| `+` / `-` / `0` | Zoom in / out / reset |
| `i` | Toggle the camera info window |
| `p` | Pause / resume |
| `q` | Quit |

**`ply_depth_object_recog.py`**

Set `PLY_PATH` in the script to a point cloud (for example
`images/3d/sessel-83cm.ply`), run it, and press any key to close the windows.

## Known limitations

- This is a prototype: there are no tests, and the scripts are standalone rather
  than a shared library.
- Configuration (resolution, thresholds, camera height) is set by editing
  constants in each script.
- Height accuracy depends on lighting, the object's surface and how much floor is
  visible.

## Roadmap

- **30 December 2026:** first release.

## License

[MIT](LICENSE) © 2026 Jonas Hinterdorfer.

`opencv_viewer_example.py` is based on an example from Intel RealSense and keeps
its original Apache 2.0 license header.
