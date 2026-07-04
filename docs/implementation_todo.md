# Implementation TODO

## 1. Confirm Session Format

Need to verify against a real captured session:

- Exact RGB image filename pattern.
- Exact event H5 dataset names.
- Which timestamp column should be used as the center of the event window.
- Whether RGB images are already undistorted or raw.

Expected capture project format:

- `frame/sync_timestamps.csv`
- `frame/*_rgb.jpg`
- `event/*.h5`

## 2. Implement Event Image Export

File: `scripts/export_calib_pairs.py`

Tasks:

- Read `sync_timestamps.csv`.
- Match each RGB frame to its event H5 slice.
- Center the event window on `rgb_visual_mapped_event_ts_us` if available.
- Fall back to `rgb_mapped_event_ts_us`.
- Accumulate events into a grayscale or polarity image.
- Save synchronized pairs and a `pairs.csv` manifest.

## 3. Implement Chessboard Detection

File: `scripts/detect_chessboard_pairs.py`

Tasks:

- Load RGB/event image pairs from `pairs.csv`.
- Detect corners with `cv2.findChessboardCornersSB`.
- Try event image variants if needed: inverted, CLAHE, thresholded.
- Save visualization images for manual review.
- Save detected corner arrays and `valid_pairs.csv`.

## 4. Implement Stereo Calibration

File: `scripts/stereo_calibrate.py`

Tasks:

- Load valid corner detections.
- Load intrinsics from `Parallel-Projection-test/data/stereo_config.json`.
- Build object points using measured `square_size_mm`.
- Run `cv2.stereoCalibrate` with `cv2.CALIB_FIX_INTRINSIC`.
- Write `stereo_config_calibrated.json`.
- Write a short calibration report.

## 5. Validate With Projection

Use `Parallel-Projection-test`:

```powershell
$env:HDF5_DISABLE_VERSION_CHECK = '1'
.\build\Release\ImagePairProcessor.exe <session_path> <new_stereo_config.json> <output_dir>
```

Check:

- `summary_*.png`
- `overlay_rgb_events_*.png`
- projection edge alignment near the calibration board and real scene edges
