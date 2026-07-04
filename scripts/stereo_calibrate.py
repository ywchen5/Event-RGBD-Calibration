from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from common import load_json, pattern_size, require_path, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fixed-intrinsic stereo calibration from detected chessboard pairs."
    )
    parser.add_argument("--detections", required=True, type=Path, help="Detection directory.")
    parser.add_argument("--calib-config", required=True, type=Path, help="Calibration config JSON.")
    parser.add_argument("--stereo-config", required=True, type=Path, help="Existing stereo config JSON.")
    parser.add_argument("--out", required=True, type=Path, help="Output calibrated stereo config JSON.")
    return parser.parse_args()


def camera_matrix(camera: dict) -> np.ndarray:
    return np.array(
        [
            [camera["fx"], 0.0, camera["cx"]],
            [0.0, camera["fy"], camera["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def distortion(camera: dict) -> np.ndarray:
    k = list(camera.get("k", []))
    p = list(camera.get("p", []))
    values = [
        k[0] if len(k) > 0 else 0.0,
        k[1] if len(k) > 1 else 0.0,
        p[0] if len(p) > 0 else 0.0,
        p[1] if len(p) > 1 else 0.0,
        k[2] if len(k) > 2 else 0.0,
    ]
    return np.array(values, dtype=np.float64).reshape(-1, 1)


def make_object_points(cols: int, rows: int, square_size_mm: float) -> np.ndarray:
    points = np.zeros((rows * cols, 3), np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    points[:, :2] = grid * float(square_size_mm)
    return points


def load_corners(path: Path) -> np.ndarray:
    data = np.load(path)
    return data["corners"].astype(np.float32)


def main() -> None:
    args = parse_args()
    calib_config = load_json(args.calib_config)
    stereo_config = load_json(args.stereo_config)
    cols, rows = pattern_size(calib_config)

    require_path(args.detections, "dir")
    valid_pairs_csv = args.detections / "valid_pairs.csv"
    require_path(valid_pairs_csv, "file")

    event_points: list[np.ndarray] = []
    rgb_points: list[np.ndarray] = []
    object_points: list[np.ndarray] = []
    pair_ids: list[str] = []
    object_template = make_object_points(cols, rows, float(calib_config["square_size_mm"]))

    with valid_pairs_csv.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            event_corners = load_corners(Path(row["event_corners_npz"]))
            rgb_corners = load_corners(Path(row["rgb_corners_npz"]))
            if len(event_corners) != rows * cols or len(rgb_corners) != rows * cols:
                continue
            event_points.append(event_corners)
            rgb_points.append(rgb_corners)
            object_points.append(object_template.copy())
            pair_ids.append(row["pair_id"])

    min_valid_pairs = int(calib_config.get("min_valid_pairs", 15))
    if len(object_points) < min_valid_pairs:
        raise RuntimeError(
            f"Need at least {min_valid_pairs} valid pairs, found {len(object_points)}. "
            "Collect more diverse calibration views or improve detection."
        )

    event_cfg = stereo_config["event"]
    rgb_cfg = stereo_config["rgb"]
    event_k = camera_matrix(event_cfg)
    rgb_k = camera_matrix(rgb_cfg)
    event_dist = distortion(event_cfg)
    rgb_dist = distortion(rgb_cfg)
    event_size = (int(event_cfg["width"]), int(event_cfg["height"]))

    flags = cv2.CALIB_FIX_INTRINSIC
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-6,
    )
    rms, _, _, _, _, r_event_to_rgb, t_event_to_rgb, _, _ = cv2.stereoCalibrate(
        object_points,
        event_points,
        rgb_points,
        event_k,
        event_dist,
        rgb_k,
        rgb_dist,
        event_size,
        flags=flags,
        criteria=criteria,
    )

    event_to_rgb = np.eye(4, dtype=np.float64)
    event_to_rgb[:3, :3] = r_event_to_rgb
    event_to_rgb[:3, 3] = t_event_to_rgb.reshape(3)

    calibrated = dict(stereo_config)
    calibrated["extrinsic_matrix_event2rgb"] = event_to_rgb.tolist()
    calibrated["mean_error"] = float(rms)
    calibrated["_calibration_report"] = {
        "valid_pair_count": len(object_points),
        "used_pair_ids": pair_ids,
        "pattern_cols": cols,
        "pattern_rows": rows,
        "square_size_mm": float(calib_config["square_size_mm"]),
        "method": "cv2.stereoCalibrate CALIB_FIX_INTRINSIC",
    }
    write_json(args.out, calibrated)

    report_path = args.out.with_suffix(".txt")
    report_path.write_text(
        "\n".join(
            [
                "Event RGBD stereo calibration report",
                f"valid_pair_count: {len(object_points)}",
                f"rms_error: {rms:.6f}",
                f"square_size_mm: {float(calib_config['square_size_mm']):.6f}",
                "extrinsic_matrix_event2rgb:",
                np.array2string(event_to_rgb, precision=8, suppress_small=False),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"RMS error: {rms:.6f}")
    print(f"Wrote calibrated config: {args.out}")
    print(f"Wrote report: {report_path}")


if __name__ == "__main__":
    main()
