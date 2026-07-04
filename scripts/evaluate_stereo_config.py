from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from common import load_json, pattern_size, require_path
from stereo_calibrate import camera_matrix, distortion, make_object_points


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Report per-pair reprojection error for a calibrated event/RGB stereo config."
    )
    parser.add_argument("--detections", required=True, type=Path, help="Oriented detection directory.")
    parser.add_argument("--calib-config", required=True, type=Path, help="Calibration config JSON.")
    parser.add_argument("--stereo-config", required=True, type=Path, help="Stereo config JSON to evaluate.")
    parser.add_argument("--out", required=True, type=Path, help="Output CSV report.")
    return parser.parse_args()


def load_corners(path: Path) -> np.ndarray:
    data = np.load(path)
    return data["corners"].astype(np.float32)


def camera_points_from_event_pose(object_points: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    r_event, _ = cv2.Rodrigues(rvec)
    return object_points @ r_event.T + tvec.reshape(1, 3)


def project_error(
    object_points: np.ndarray,
    observed: np.ndarray,
    camera_k: np.ndarray,
    camera_dist: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> float:
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_k, camera_dist)
    delta = projected.reshape(-1, 2) - observed.reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))


def main() -> None:
    args = parse_args()
    calib_config = load_json(args.calib_config)
    stereo_config = load_json(args.stereo_config)
    cols, rows = pattern_size(calib_config)
    object_points = make_object_points(cols, rows, float(calib_config["square_size_mm"]))

    require_path(args.detections, "dir")
    valid_pairs_csv = args.detections / "valid_pairs.csv"
    require_path(valid_pairs_csv, "file")

    event_cfg = stereo_config["event"]
    rgb_cfg = stereo_config["rgb"]
    event_k = camera_matrix(event_cfg)
    rgb_k = camera_matrix(rgb_cfg)
    event_dist = distortion(event_cfg)
    rgb_dist = distortion(rgb_cfg)
    event_to_rgb = np.array(stereo_config["extrinsic_matrix_event2rgb"], dtype=np.float64)
    r_event_to_rgb = event_to_rgb[:3, :3]
    t_event_to_rgb = event_to_rgb[:3, 3]

    rows_out: list[dict[str, str | float]] = []
    with valid_pairs_csv.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            event_corners = load_corners(Path(row["event_corners_npz"]))
            rgb_corners = load_corners(Path(row["rgb_corners_npz"]))

            ok, rvec_event, tvec_event = cv2.solvePnP(
                object_points,
                event_corners,
                event_k,
                event_dist,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                continue

            event_error = project_error(
                object_points,
                event_corners,
                event_k,
                event_dist,
                rvec_event,
                tvec_event,
            )

            points_event = camera_points_from_event_pose(object_points, rvec_event, tvec_event)
            points_rgb = points_event @ r_event_to_rgb.T + t_event_to_rgb.reshape(1, 3)
            rvec_rgb = np.zeros((3, 1), dtype=np.float64)
            tvec_rgb = np.zeros((3, 1), dtype=np.float64)
            rgb_error = project_error(points_rgb, rgb_corners, rgb_k, rgb_dist, rvec_rgb, tvec_rgb)

            rows_out.append(
                {
                    "pair_id": row["pair_id"],
                    "event_reprojection_px": event_error,
                    "rgb_reprojection_px": rgb_error,
                    "combined_px": (event_error + rgb_error) / 2.0,
                    "source_view": row.get("source_view", ""),
                    "source_pair_id": row.get("source_pair_id", ""),
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as out_f:
        fieldnames = [
            "pair_id",
            "event_reprojection_px",
            "rgb_reprojection_px",
            "combined_px",
            "source_view",
            "source_pair_id",
        ]
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    if rows_out:
        event_values = np.array([float(row["event_reprojection_px"]) for row in rows_out])
        rgb_values = np.array([float(row["rgb_reprojection_px"]) for row in rows_out])
        print(f"Pairs: {len(rows_out)}")
        print(f"Event reprojection RMS mean: {event_values.mean():.4f} px")
        print(f"RGB reprojection RMS mean: {rgb_values.mean():.4f} px")
        print(f"RGB reprojection RMS max: {rgb_values.max():.4f} px")
    print(f"Wrote: {args.out}")


if __name__ == "__main__":
    main()
