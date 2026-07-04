# Event RGBD Calibration

Offline preparation project for calibrating a stereo pair made of:

- Left camera: Orbbec Femto Bolt RGBD camera
- Right camera: Prophesee EVK4 event camera
- Calibration target: blinking HTML chessboard

This project is intentionally separate from the capture project and the
projection project. The intended workflow is:

1. Export synchronized RGB and event calibration images from a captured session.
2. Detect chessboard corners in both image streams.
3. Run stereo calibration and write a new projection config.
4. Validate the result with `Parallel-Projection-test`.

## Related Projects

- Capture: `D:\ywchen\Event-RGBD-Collector`
- Projection/validation: `D:\ywchen\Parallel-Projection-test`
- HTML pattern: `D:\ywchen\EVENT_RGB_SYNC_TEST_PATTERN\metavision_calibration_pattern_chessboard.html`

## Pattern

Open the pattern full-screen with:

```text
file:///D:/ywchen/EVENT_RGB_SYNC_TEST_PATTERN/metavision_calibration_pattern_chessboard.html?rows=6&cols=9
```

The OpenCV chessboard size is:

```text
pattern_size = (9, 6)
```

This means 9 inner corners along columns and 6 inner corners along rows.

Before final calibration, measure the physical square size on the display and
update `configs/calibration_config.json`.

## Planned Commands

Export synchronized image pairs:

```powershell
python .\scripts\export_calib_pairs.py --session <session_path> --config .\configs\calibration_config.json --out .\outputs\calib_export
```

Detect chessboard corners:

```powershell
python .\scripts\detect_chessboard_pairs.py --input .\outputs\calib_export --config .\configs\calibration_config.json --out .\outputs\detections
```

Run stereo calibration:

```powershell
python .\scripts\stereo_calibrate.py --detections .\outputs\detections --calib-config .\configs\calibration_config.json --stereo-config D:\ywchen\Parallel-Projection-test\data\stereo_config.json --out .\outputs\stereo_config_calibrated.json
```

For the first usable July 3 calibration set, normalize corner order before
stereo calibration:

```powershell
python .\scripts\apply_corner_orientation.py `
  --detections .\outputs\selected_initial_20260703 `
  --config .\configs\calibration_config.json `
  --orientation-config .\configs\initial_corner_orientation_20260703.json `
  --out .\outputs\selected_initial_oriented_20260703

python .\scripts\stereo_calibrate.py `
  --detections .\outputs\selected_initial_oriented_20260703 `
  --calib-config .\configs\calibration_config.json `
  --stereo-config D:\ywchen\Parallel-Projection-test\data\stereo_config.json `
  --out .\outputs\selected_initial_oriented_20260703\stereo_config_initial_oriented.json
```

The current recommended initial result excludes the outlier
`data702_9_down_close_000000`:

```text
outputs\selected_initial_oriented_no_data702_9_20260703\stereo_config_initial_oriented_no_data702_9.json
```

This candidate used 17 views and reported:

```text
stereoCalibrate RMS: 0.456732 px
mean event reprojection: 0.4183 px
mean RGB reprojection: 0.5897 px
max RGB reprojection: 0.9775 px
```

## Current Status

The project currently contains scaffolding and TODO markers. The next steps are
listed in `docs/implementation_todo.md`.
