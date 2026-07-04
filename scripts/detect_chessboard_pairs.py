from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from common import load_json, pattern_size, require_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect chessboard corners in exported RGB/event calibration pairs."
    )
    parser.add_argument("--input", required=True, type=Path, help="Export directory with pairs.csv.")
    parser.add_argument("--config", required=True, type=Path, help="Calibration config JSON.")
    parser.add_argument("--out", required=True, type=Path, help="Detection output directory.")
    parser.add_argument("--pair-start", type=int, default=0, help="First pair index to process.")
    parser.add_argument("--pair-limit", type=int, default=0, help="Maximum number of pairs to process; 0 means all.")
    parser.add_argument(
        "--rgb-extra-enhance",
        action="store_true",
        help="Try extra RGB-only enhancement variants such as gamma and percentile stretch.",
    )
    return parser.parse_args()


def gamma_correct(gray: np.ndarray, gamma: float) -> np.ndarray:
    table = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(gray, table)


def percentile_stretch(gray: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    lo, hi = np.percentile(gray, (low, high))
    if hi <= lo + 1:
        return gray.copy()
    stretched = (gray.astype(np.float32) - float(lo)) * (255.0 / float(hi - lo))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def image_variants(gray: np.ndarray, extra_rgb_enhance: bool = False) -> list[tuple[str, np.ndarray]]:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    variants = [
        ("gray", gray),
        ("inverted", cv2.bitwise_not(gray)),
        ("clahe", clahe.apply(gray)),
        ("clahe_inverted", cv2.bitwise_not(clahe.apply(gray))),
        ("blurred", blurred),
    ]

    if extra_rgb_enhance:
        stretched = percentile_stretch(gray)
        clahe_stretched = clahe.apply(stretched)
        gamma_dark = gamma_correct(gray, 1.3)
        gamma_light = gamma_correct(gray, 0.7)
        variants.extend(
            [
                ("stretch_p2_p98", stretched),
                ("stretch_p2_p98_inverted", cv2.bitwise_not(stretched)),
                ("clahe_stretch_p2_p98", clahe_stretched),
                ("gamma_1_3", gamma_dark),
                ("gamma_1_3_clahe", clahe.apply(gamma_dark)),
                ("gamma_0_7", gamma_light),
                ("gamma_0_7_clahe", clahe.apply(gamma_light)),
            ]
        )

    # Event images are often gray background plus sparse positive/negative
    # activity inside only half of the blinking chessboard squares. Turn that
    # into a solid occupancy chessboard before asking OpenCV for corners.
    active = (np.abs(gray.astype(np.int16) - 127) > 20).astype(np.uint8) * 255
    for k in (5, 9, 15, 25):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        closed = cv2.morphologyEx(active, cv2.MORPH_CLOSE, kernel, iterations=2 if k == 5 else 1)
        variants.append((f"event_active_closed_{k}", closed))
        variants.append((f"event_active_closed_{k}_inverted", cv2.bitwise_not(closed)))

    return variants


def detect_corners(
    image_path: Path,
    board_size: tuple[int, int],
    extra_rgb_enhance: bool = False,
) -> tuple[bool, np.ndarray | None, str]:
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return False, None, "unreadable"

    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
    variants = image_variants(gray, extra_rgb_enhance=extra_rgb_enhance)
    for name, candidate in variants:
        ok, corners = cv2.findChessboardCornersSB(candidate, board_size, flags)
        if ok:
            return True, corners.astype(np.float32), name

    legacy_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    for name, candidate in variants:
        ok, corners = cv2.findChessboardCorners(candidate, board_size, legacy_flags)
        if ok:
            criteria = (
                cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.001,
            )
            corners = cv2.cornerSubPix(candidate, corners, (11, 11), (-1, -1), criteria)
            return True, corners.astype(np.float32), f"legacy_{name}"

    return False, None, "failed"


def draw_detection(image_path: Path, out_path: Path, board_size: tuple[int, int], corners: np.ndarray | None, ok: bool) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return
    if corners is not None:
        cv2.drawChessboardCorners(image, board_size, corners, ok)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), image)


def main() -> None:
    args = parse_args()
    config = load_json(args.config)
    board_size = pattern_size(config)

    require_path(args.input, "dir")
    pairs_csv = args.input / "pairs.csv"
    require_path(pairs_csv, "file")
    args.out.mkdir(parents=True, exist_ok=True)

    corners_dir = args.out / "corners"
    vis_dir = args.out / "visualizations"
    corners_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    valid_csv = args.out / "valid_pairs.csv"
    rejected_csv = args.out / "rejected_pairs.csv"
    with pairs_csv.open("r", newline="", encoding="utf-8-sig") as in_f, \
            valid_csv.open("w", newline="", encoding="utf-8") as valid_f, \
            rejected_csv.open("w", newline="", encoding="utf-8") as rejected_f:
        reader = csv.DictReader(in_f)
        valid_fields = [
            "pair_id",
            "rgb_path",
            "event_path",
            "rgb_corners_npz",
            "event_corners_npz",
            "rgb_detection_variant",
            "event_detection_variant",
        ]
        rejected_fields = ["pair_id", "rgb_path", "event_path", "rgb_status", "event_status"]
        valid_writer = csv.DictWriter(valid_f, fieldnames=valid_fields)
        rejected_writer = csv.DictWriter(rejected_f, fieldnames=rejected_fields)
        valid_writer.writeheader()
        rejected_writer.writeheader()

        valid_count = 0
        rejected_count = 0
        for row_index, row in enumerate(reader):
            if row_index < args.pair_start:
                continue
            if args.pair_limit > 0 and row_index >= args.pair_start + args.pair_limit:
                break

            pair_id = row["pair_id"]
            rgb_path = Path(row["rgb_path"])
            event_path = Path(row["event_path"])

            rgb_ok, rgb_corners, rgb_variant = detect_corners(
                rgb_path,
                board_size,
                extra_rgb_enhance=args.rgb_extra_enhance,
            )
            event_ok, event_corners, event_variant = detect_corners(event_path, board_size)

            draw_detection(rgb_path, vis_dir / f"{pair_id}_rgb.png", board_size, rgb_corners, rgb_ok)
            draw_detection(event_path, vis_dir / f"{pair_id}_event.png", board_size, event_corners, event_ok)

            if rgb_ok and event_ok and rgb_corners is not None and event_corners is not None:
                rgb_npz = corners_dir / f"{pair_id}_rgb_corners.npz"
                event_npz = corners_dir / f"{pair_id}_event_corners.npz"
                np.savez_compressed(rgb_npz, corners=rgb_corners)
                np.savez_compressed(event_npz, corners=event_corners)
                valid_writer.writerow(
                    {
                        "pair_id": pair_id,
                        "rgb_path": str(rgb_path),
                        "event_path": str(event_path),
                        "rgb_corners_npz": str(rgb_npz),
                        "event_corners_npz": str(event_npz),
                        "rgb_detection_variant": rgb_variant,
                        "event_detection_variant": event_variant,
                    }
                )
                valid_count += 1
            else:
                rejected_writer.writerow(
                    {
                        "pair_id": pair_id,
                        "rgb_path": str(rgb_path),
                        "event_path": str(event_path),
                        "rgb_status": rgb_variant,
                        "event_status": event_variant,
                    }
                )
                rejected_count += 1

    print(f"Valid pairs: {valid_count}")
    print(f"Rejected pairs: {rejected_count}")
    print(f"Detections: {args.out}")


if __name__ == "__main__":
    main()
