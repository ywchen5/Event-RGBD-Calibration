from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from common import load_json, pattern_size, require_path


VALID_TRANSFORMS = {"id", "rot180", "flip_h", "flip_v"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize detected chessboard corner order before stereo calibration."
    )
    parser.add_argument("--detections", required=True, type=Path, help="Detection directory with valid_pairs.csv.")
    parser.add_argument("--config", required=True, type=Path, help="Calibration config JSON.")
    parser.add_argument(
        "--orientation-config",
        required=True,
        type=Path,
        help="JSON mapping pair_id to event/rgb corner-order transforms.",
    )
    parser.add_argument("--out", required=True, type=Path, help="Output detection directory.")
    return parser.parse_args()


def transform_corners(corners: np.ndarray, cols: int, rows: int, mode: str) -> np.ndarray:
    if mode not in VALID_TRANSFORMS:
        raise ValueError(f"Unsupported corner transform '{mode}'. Expected one of {sorted(VALID_TRANSFORMS)}.")
    shaped = corners.reshape(rows, cols, 1, 2)
    if mode == "id":
        oriented = shaped
    elif mode == "rot180":
        oriented = shaped[::-1, ::-1]
    elif mode == "flip_h":
        oriented = shaped[:, ::-1]
    elif mode == "flip_v":
        oriented = shaped[::-1, :]
    return oriented.reshape(rows * cols, 1, 2).astype(np.float32)


def load_corners(path: Path) -> np.ndarray:
    data = np.load(path)
    return data["corners"].astype(np.float32)


def resolve_path(path_text: str, base_dir: Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return base_dir / path


def main() -> None:
    args = parse_args()
    calib_config = load_json(args.config)
    cols, rows = pattern_size(calib_config)
    orientation_config = load_json(args.orientation_config)
    orientation_by_pair_id = orientation_config.get("orientation_by_pair_id", {})

    require_path(args.detections, "dir")
    valid_pairs_csv = args.detections / "valid_pairs.csv"
    require_path(valid_pairs_csv, "file")

    args.out.mkdir(parents=True, exist_ok=True)
    corners_dir = args.out / "corners"
    corners_dir.mkdir(parents=True, exist_ok=True)

    with valid_pairs_csv.open("r", newline="", encoding="utf-8-sig") as in_f:
        reader = csv.DictReader(in_f)
        source_rows = list(reader)
        source_fields = list(reader.fieldnames or [])

    extra_fields = ["event_orientation_fix", "rgb_orientation_fix"]
    fieldnames = source_fields + [field for field in extra_fields if field not in source_fields]

    output_rows: list[dict[str, str]] = []
    missing_pair_ids: list[str] = []
    project_root = Path(__file__).resolve().parents[1]

    for row in source_rows:
        pair_id = row["pair_id"]
        fixes = orientation_by_pair_id.get(pair_id)
        if fixes is None:
            missing_pair_ids.append(pair_id)
            continue

        event_fix = fixes.get("event", "id")
        rgb_fix = fixes.get("rgb", "id")
        event_corners = transform_corners(
            load_corners(resolve_path(row["event_corners_npz"], project_root)),
            cols,
            rows,
            event_fix,
        )
        rgb_corners = transform_corners(
            load_corners(resolve_path(row["rgb_corners_npz"], project_root)),
            cols,
            rows,
            rgb_fix,
        )

        event_npz = corners_dir / f"{pair_id}_event_corners.npz"
        rgb_npz = corners_dir / f"{pair_id}_rgb_corners.npz"
        np.savez_compressed(event_npz, corners=event_corners)
        np.savez_compressed(rgb_npz, corners=rgb_corners)

        out_row = dict(row)
        out_row["event_corners_npz"] = str(event_npz)
        out_row["rgb_corners_npz"] = str(rgb_npz)
        out_row["event_orientation_fix"] = event_fix
        out_row["rgb_orientation_fix"] = rgb_fix
        output_rows.append(out_row)

    if missing_pair_ids:
        missing = ", ".join(missing_pair_ids)
        raise RuntimeError(f"Missing orientation entries for pair_id(s): {missing}")

    out_csv = args.out / "valid_pairs.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Oriented pairs: {len(output_rows)}")
    print(f"Wrote: {out_csv}")


if __name__ == "__main__":
    main()
