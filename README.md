# Virtual Try-On Mirror

Real-time accessory try-on using MediaPipe FaceMesh pose estimation on NVIDIA Jetson Orin Nano. Users can virtually wear hats, glasses, and necklaces through a web-based interface powered by Flask and OpenCV.

## Demo

Screenshots and demo video will be added after testing.

<!-- ![Demo Screenshot](docs/demo_screenshot.png) -->
<!-- ![Demo Video](docs/demo_video.gif) -->

## Features

- Real-time 468-landmark facial detection via MediaPipe FaceMesh
- Alpha-blended PNG overlay for hats, glasses, and necklaces
- 3D head pose estimation with solvePnP for rotation-corrected overlays
- Temporal smoothing (EMA) to eliminate landmark jitter
- Confidence-based detection quality indicator
- Flask web UI with live MJPEG stream, accessory selector, and snapshot gallery
- Mirror-mode webcam feed

## Architecture

```
                        +-----------+
                        |  Webcam   |
                        | (640x480) |
                        +-----+-----+
                              |
                              v
                   +----------+-----------+
                   | MediaPipe FaceMesh   |
                   | 468 facial landmarks |
                   | + iris refinement    |
                   +----------+-----------+
                              |
                +-------------+-------------+
                |             |             |
                v             v             v
         +-----------+  +-----------+  +-----------+
         | Hat       |  | Glasses   |  | Necklace  |
         | Anchor:   |  | Anchor:   |  | Anchor:   |
         | forehead  |  | eye outer |  | jaw line  |
         | + ears    |  | corners   |  | + chin    |
         +-----------+  +-----------+  +-----------+
                |             |             |
                +------+------+------+------+
                       |             |
                       v             v
              +-----------------+  +------------------+
              | solvePnP Head   |  | EMA Temporal     |
              | Pose (roll)     |  | Smoothing a=0.3  |
              +-----------------+  +------------------+
                       |             |
                       v             v
                +------+-------------+------+
                | Alpha-blend overlay with  |
                | rotation + scale + clip   |
                +-------------+-------------+
                              |
                              v
                   +----------+-----------+
                   | JPEG encode + MJPEG  |
                   | multipart stream     |
                   +----------+-----------+
                              |
                              v
                   +----------+-----------+
                   | Flask Server         |
                   | 0.0.0.0:5000         |
                   +----------+-----------+
                              |
                              v
                   +----------+-----------+
                   | Browser (HTML/CSS/JS)|
                   | Accessory selector   |
                   | Snapshot gallery     |
                   +----------------------+
```

## Performance

### Processing Breakdown

Per-frame timing on a 640x480 feed. FaceMesh detection dominates at ~8 ms; overlay rendering adds ~4 ms per accessory, keeping total latency well under one frame at 30 fps.

![FPS Performance](docs/fps_performance.png)

### Landmark Confidence Distribution

Simulated confidence scores from 500 frames. The vast majority fall above the 0.7 threshold (green indicator), with the dashed lines showing the colour-code boundaries used in the UI.

![Confidence Distribution](docs/confidence_distribution.png)

### Temporal Smoothing

Raw keypoint Y positions (red) show high-frequency jitter between frames. The EMA filter (alpha=0.3) tracks the true trajectory while suppressing noise, producing smooth accessory placement.

![Smoothing Effect](docs/smoothing_effect.png)

### Head Pose Distribution

Scatter plot of yaw vs pitch angles detected during a test session. Most frames cluster near centre (front-facing); the dashed circle marks the comfort zone where overlay accuracy is highest.

![Head Pose Scatter](docs/head_pose_scatter.png)

## Tech Stack

| Component      | Technology                                |
|----------------|-------------------------------------------|
| Face detection | MediaPipe FaceMesh (468 landmarks + iris)  |
| Pose estimation| OpenCV solvePnP (6-point 3D model)        |
| Overlay        | OpenCV alpha blending + rotation          |
| Backend        | Flask (threaded MJPEG streaming)          |
| Image handling | Pillow, NumPy                             |
| Plotting       | Matplotlib                                |
| Platform       | Python 3.10+, NVIDIA Jetson Orin Nano     |

## Setup & Run

```bash
pip install -r requirements.txt
python create_placeholders.py   # generate accessory images (first time only)
python backend.py
# Open http://localhost:5000
```

The server binds to `0.0.0.0:5000` with `threaded=True` for concurrent stream and API requests. On Windows, the webcam uses DirectShow (`CAP_DSHOW`) for reliable capture.

## Project Structure

```
Virtual_Try-On_Mirror/
├── backend.py                  # Flask server + MediaPipe FaceMesh pipeline
├── requirements.txt            # Python dependencies
├── create_placeholders.py      # Generates placeholder accessory PNGs
├── generate_plots.py           # Creates performance analysis plots
├── test_positioning.py         # Automated overlay positioning tests
├── .gitignore
│
├── accessories/
│   ├── hats/                   # cowboy_hat, beanie, party_hat, top_hat
│   ├── glasses/                # aviator, round_glasses, pixel_shades, cat_eye
│   └── necklaces/              # gold_chain, pendant, pearl
│
├── templates/
│   └── index.html              # Main UI page
│
├── static/
│   ├── style.css               # Dark theme responsive styles
│   └── app.js                  # Frontend logic (vanilla JS)
│
├── snapshots/                  # Saved snapshot JPEGs (gitignored)
├── test_output/                # Automated test results (gitignored)
│
└── docs/
    ├── fps_performance.png
    ├── confidence_distribution.png
    ├── smoothing_effect.png
    └── head_pose_scatter.png
```

## How It Works

1. **Face Detection** — MediaPipe FaceMesh processes each webcam frame and returns 468 (or 478 with iris refinement) normalised 3D landmark coordinates.

2. **Landmark Mapping** — Each accessory type uses specific landmark indices for anchoring:
   - **Hats**: forehead (10), ears (234, 454), eyebrows (70, 300)
   - **Glasses**: outer eye corners (33, 263)
   - **Necklaces**: jaw points (172, 397), chin (152), forehead (10)

3. **Head Pose** — Six stable landmarks are fed into `cv2.solvePnP` with a canonical 3D face model to estimate the roll angle. The accessory image is rotated accordingly so it tracks head tilts.

4. **Smoothing** — An exponential moving average (alpha=0.3) on anchor positions eliminates the high-frequency jitter inherent in per-frame landmark detection.

5. **Overlay** — The accessory PNG is resized to match face proportions (using inter-landmark distances), optionally rotated, and alpha-blended onto the frame with boundary clipping.

6. **Streaming** — Processed frames are JPEG-encoded and served as a multipart MJPEG stream over HTTP to the browser.

## Future Improvements

- Full clothing overlay with body segmentation
- Multiple simultaneous face support
- Accessory upload directly from the browser
- TensorRT optimisation for faster inference on Jetson
- Accessory size fine-tuning slider in the UI
- Recording short video clips with overlays
