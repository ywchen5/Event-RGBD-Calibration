from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import h5py
import numpy as np

from common import load_json, require_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export synchronized RGB and accumulated-event calibration image pairs."
    )
    parser.add_argument("--session", required=True, type=Path, help="Captured session directory.")
    parser.add_argument("--config", required=True, type=Path, help="Calibration config JSON.")
    parser.add_argument("--out", required=True, type=Path, help="Output export directory.")
    return parser.parse_args()


def choose_event_center(row: dict[str, str]) -> int:
    for key in ("rgb_visual_mapped_event_ts_us", "rgb_mapped_event_ts_us"):
        value = row.get(key, "")
        if value not in ("", "-1"):
            return int(round(float(value)))
    start_ts = int(round(float(row["event_start_ts_us"])))
    end_ts = int(round(float(row["event_end_ts_us"])))
    return (start_ts + end_ts) // 2


def index_event_files(event_dir: Path) -> list[dict[str, int | Path]]:
    indexed: list[dict[str, int | Path]] = []
    for h5_path in sorted(event_dir.glob("*.h5")):
        with h5py.File(h5_path, "r") as f:
            indexed.append(
                {
                    "path": h5_path,
                    "start_ts": int(f.attrs["start_ts"]),
                    "end_ts": int(f.attrs["end_ts"]),
                }
            )
    return indexed


def event_file_for_window(
    event_index: list[dict[str, int | Path]],
    center_ts: int,
    start_ts: int,
    end_ts: int,
) -> Path | None:
    for item in event_index:
        if int(item["start_ts"]) <= center_ts <= int(item["end_ts"]):
            return Path(item["path"])

    best_path: Path | None = None
    best_overlap = 0
    for item in event_index:
        overlap = min(end_ts, int(item["end_ts"])) - max(start_ts, int(item["start_ts"]))
        if overlap > best_overlap:
            best_overlap = overlap
            best_path = Path(item["path"])
    return best_path


def accumulate_events(h5_path: Path, start_ts: int, end_ts: int, width: int, height: int) -> np.ndarray:
    image = np.full((height, width), 127, dtype=np.uint8)
    with h5py.File(h5_path, "r") as f:
        events = f["events"][:]

    if events.size == 0:
        return image

    mask = (events["t"] >= start_ts) & (events["t"] <= end_ts)
    events = events[mask]
    if events.size == 0:
        return image

    x = events["x"].astype(np.int64)
    y = events["y"].astype(np.int64)
    p = events["p"]
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x = x[valid]
    y = y[valid]
    p = p[valid]

    pos = p > 0
    image[y[pos], x[pos]] = 255
    image[y[~pos], x[~pos]] = 0
    return image


def main() -> None:
    args = parse_args()
    config = load_json(args.config)

    require_path(args.session, "dir")
    sync_csv = args.session / config["sync_csv"]
    event_dir = args.session / config["event_dir"]

    require_path(sync_csv, "file")
    require_path(event_dir, "dir")

    rgb_out = args.out / "rgb"
    event_out = args.out / "event"
    rgb_out.mkdir(parents=True, exist_ok=True)
    event_out.mkdir(parents=True, exist_ok=True)

    width = int(config["event_width"])
    height = int(config["event_height"])
    before_us = int(config["event_window_before_us"])
    after_us = int(config["event_window_after_us"])
    event_index = index_event_files(event_dir)
    if not event_index:
        raise FileNotFoundError(f"No H5 event files found in {event_dir}")

    manifest_path = args.out / "pairs.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pair_id",
                "rgb_path",
                "event_path",
                "rgb_source_path",
                "event_source_path",
                "event_center_ts_us",
                "event_start_ts_us",
                "event_end_ts_us",
            ],
        )
        writer.writeheader()
        with sync_csv.open("r", newline="", encoding="utf-8-sig") as sync_f:
            reader = csv.DictReader(sync_f)
            pair_id = 0
            for row in reader:
                rgb_name = row.get("rgb_file", "")
                if not rgb_name:
                    continue

                rgb_source = args.session / "frame" / rgb_name
                center_ts = choose_event_center(row)
                event_start_ts = center_ts - before_us
                event_end_ts = center_ts + after_us
                event_source = event_file_for_window(
                    event_index,
                    center_ts,
                    event_start_ts,
                    event_end_ts,
                )
                if event_source is None or not rgb_source.is_file() or not event_source.is_file():
                    continue

                pair_name = f"{pair_id:06d}"
                rgb_dest = rgb_out / f"{pair_name}.png"
                event_dest = event_out / f"{pair_name}.png"

                rgb = cv2.imread(str(rgb_source), cv2.IMREAD_COLOR)
                if rgb is None:
                    shutil.copy2(rgb_source, rgb_dest)
                else:
                    cv2.imwrite(str(rgb_dest), rgb)

                event_image = accumulate_events(event_source, event_start_ts, event_end_ts, width, height)
                cv2.imwrite(str(event_dest), event_image)

                writer.writerow(
                    {
                        "pair_id": pair_name,
                        "rgb_path": str(rgb_dest),
                        "event_path": str(event_dest),
                        "rgb_source_path": str(rgb_source),
                        "event_source_path": str(event_source),
                        "event_center_ts_us": center_ts,
                        "event_start_ts_us": event_start_ts,
                        "event_end_ts_us": event_end_ts,
                    }
                )
                pair_id += 1

    print(f"Exported pairs to {args.out}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
