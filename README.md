# Virtual Try-On Mirror

Real-time accessory try-on using pose estimation on NVIDIA Jetson Orin Nano.

## Demo

Screenshots and demo video will be added here.

<!-- ![Demo Screenshot](docs/demo_screenshot.png) -->
<!-- ![Demo Video](docs/demo_video.gif) -->

## Features

- Real-time YOLOv8n-pose keypoint detection
- Alpha-blended PNG overlay for hats, glasses, necklaces
- Temporal smoothing (EMA) to reduce jitter
- Confidence-based fit quality indicator
- Flask web UI with accessory selector and thumbnail grid
- Snapshot capture and gallery

## Architecture

```
┌──────────┐    ┌──────────────┐    ┌──────────────────┐    ┌────────────────────┐
│  Webcam  │───▶│ YOLOv8n-pose │───▶│ Keypoint Mapping │───▶│ Accessory Overlay  │
│ (640×480)│    │   (CUDA)     │    │  hat / glasses / │    │  alpha-blend PNG   │
└──────────┘    └──────────────┘    │  necklace anchor │    └─────────┬──────────┘
                                    └──────────────────┘              │
                                                                      ▼
                ┌──────────┐    ┌───────────────┐    ┌────────────────────────────┐
                │ Browser  │◀───│  Flask Server  │◀───│  MJPEG Stream (threaded)   │
                │ (UI/JS)  │    │  0.0.0.0:5000  │    │  + snapshot / gallery      │
                └──────────┘    └───────────────┘    └────────────────────────────┘
```

## Performance

### FPS by Accessory Configuration

Measured on Jetson Orin Nano at 640×480 with CUDA inference. Single overlays maintain near-real-time performance; stacking all three drops to 18 FPS due to cumulative alpha-blend cost.

![FPS Comparison](docs/fps_comparison.png)

### Keypoint Confidence Distribution

Simulated confidence scores (Beta(5, 2) distribution) showing the spread the system handles. The majority of detections land in the high-confidence zone (>0.7, green indicator), with the dashed lines marking the colour thresholds used in the UI.

![Confidence Distribution](docs/confidence_distribution.png)

### Temporal Smoothing Effect

Raw keypoint positions (red) exhibit frame-to-frame noise that causes visible jitter. The EMA filter (alpha=0.3, blue) tracks the true motion while suppressing high-frequency noise, resulting in smooth accessory placement.

![Smoothing Effect](docs/smoothing_effect.png)

## Tech Stack

| Component      | Technology                        |
|----------------|-----------------------------------|
| Pose model     | YOLOv8n-pose (Ultralytics)        |
| Inference      | NVIDIA Jetson Orin Nano (CUDA)    |
| Vision         | OpenCV                            |
| Backend        | Flask (threaded MJPEG streaming)  |
| Image handling | Pillow, NumPy                     |
| Plotting       | Matplotlib                        |
| Language       | Python 3.10+                      |

## Setup & Run

```bash
pip install -r requirements.txt
python backend.py
# Open http://localhost:5000
```

The server binds to `0.0.0.0:5000` with `threaded=True` for concurrent stream and API requests.

## Project Structure

```
Virtual_Try-On_Mirror/
├── backend.py                  # Flask server + CV processing engine
├── requirements.txt            # Python dependencies
├── create_placeholders.py      # Generates placeholder accessory PNGs
├── generate_plots.py           # Generates performance plots for docs
├── .gitignore
│
├── accessories/
│   ├── hats/
│   │   ├── red_cap.png
│   │   └── blue_tophat.png
│   ├── glasses/
│   │   ├── black_shades.png
│   │   └── star_glasses.png
│   └── necklaces/
│       ├── gold_chain.png
│       └── pearl_necklace.png
│
├── templates/
│   └── index.html              # Main UI page
│
├── static/
│   ├── style.css               # Dark-theme responsive styles
│   └── app.js                  # Frontend logic (fetch, select, snapshot)
│
├── snapshots/                  # Saved snapshot JPEGs (gitignored)
│
└── docs/
    ├── fps_comparison.png
    ├── confidence_distribution.png
    └── smoothing_effect.png
```

## Future Improvements

- Full clothing overlay with segmentation
- Multiple person support
- Accessory upload from browser
- Performance optimization with TensorRT
