# UAV Trajectory Prediction

This project tracks UAVs in video and predicts where they will appear in the frame. YOLO26s detects the objects, ByteTrack links detections across frames, and either a Transformer or an interacting multiple model (IMM) predictor estimates the future path. The default Transformer uses 30 observed positions to predict the next two seconds at 30 Hz.

## Run the app

Use Python 3.9–3.11. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the model weights at these paths, or set their locations in a copy of `settings.example.json`:

| Model | Default path |
| --- | --- |
| YOLO26s | `App/models/yolo/best.pt` |
| Transformer (L30/H60) | `App/models/trajectory/multiscale_v19/best.pth` |

Model weights and experimental datasets are supplied separately. Paths in a settings file are resolved relative to that file.

```sh
python -m App.app
python -m App.app --config settings.json --headless /path/to/video.mp4
```

The desktop app accepts local video files, web video URLs, and RTSP streams. Use **Analysis** to process every frame of a file or **Realtime** to keep playback moving when processing falls behind. The overlay controls let you show the track history and compare the Transformer and IMM forecasts.

For footage from a moving camera, select **Moving camera** in the source settings and reopen the video. This compensates for estimated background motion in the image. Forecast coordinates are still in pixels.

## Session output

Sessions are saved under `App/runs/` by default. The output includes the settings used, tracked boxes, forecast coordinates, frame timings, and camera transforms. **Export session** also generates trajectory and forecast plots.

## Experiments

The local training and evaluation scripts take a JSON manifest. Each entry in `files` specifies a dataset `path`, a `split` (`train`, `validation`, or `test`), and a source `group`. Each dataset file contains NumPy arrays `X` for observed positions and `Y` for future positions, both shaped as samples × steps × 2. Keep windows from the same source in one split.

```sh
python -m experiments.train manifest.json --output App/runs/absolute_mse
python -m experiments.evaluate manifest.json App/runs/absolute_mse/best.pth \
  --width 1920 --height 1080 --output evaluation.json
```

Use the frame dimensions that match the coordinates in your dataset. The evaluator converts normalized targets to pixels before computing trajectory errors. Dataset preparation, comparison models, and benchmark scripts are in `experiments/kaggle/`.

## Tests

```sh
python -m pytest
```

The checkpoint integration tests use the Transformer weights at the default path.
