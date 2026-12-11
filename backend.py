"""
Virtual Try-On Mirror — Core CV Engine + Flask Server

Provides real-time pose estimation via YOLOv8n-pose and accessory overlay
functions for hat, glasses, and necklace placement. Serves the web UI and
MJPEG video stream over Flask. Designed for Jetson ARM64 with CUDA
acceleration.
"""

import os
import threading
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Flask application
# ---------------------------------------------------------------------------

app = Flask(__name__)

os.makedirs("snapshots", exist_ok=True)

# ---------------------------------------------------------------------------
# Model & capture initialisation
# ---------------------------------------------------------------------------

model = YOLO("yolov8n-pose.pt")

cap = cv2.VideoCapture(0)          # /dev/video0
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ---------------------------------------------------------------------------
# Global state — set by Flask routes later
# ---------------------------------------------------------------------------

selected_accessories = {
    "hat": None,        # path to PNG or None
    "glasses": None,
    "necklace": None,
}

# Latest processed frame for snapshot capture
_latest_frame = None
_frame_lock = threading.Lock()

# Temporal smoothing history: {accessory_type: (x, y)}
_smooth_positions = {}

# Exponential moving average factor
_EMA_ALPHA = 0.3

# ---------------------------------------------------------------------------
# YOLO keypoint indices (COCO pose format)
# ---------------------------------------------------------------------------

KP_LEFT_EYE = 1
KP_RIGHT_EYE = 2
KP_LEFT_EAR = 3
KP_RIGHT_EAR = 4
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6

# ---------------------------------------------------------------------------
# Keypoint mapping
# ---------------------------------------------------------------------------


def get_anchor_hat(keypoints, confidences):
    """Return anchor point and reference distance for a hat overlay.

    The anchor is the midpoint of the left ear and right ear, shifted upward
    by 50 % of the inter-ear distance so the hat sits above the head.

    Returns:
        (anchor_x, anchor_y, ref_distance, avg_confidence) or None when the
        required keypoints are not visible.
    """
    lx, ly = keypoints[KP_LEFT_EAR]
    rx, ry = keypoints[KP_RIGHT_EAR]
    cl, cr = confidences[KP_LEFT_EAR], confidences[KP_RIGHT_EAR]

    if cl < 0.1 or cr < 0.1:
        return None

    mx = (lx + rx) / 2.0
    my = (ly + ry) / 2.0
    dist = np.hypot(rx - lx, ry - ly)

    # Shift upward by 50 % of ear distance
    anchor_y = my - dist * 0.5

    return mx, anchor_y, dist, (cl + cr) / 2.0


def get_anchor_glasses(keypoints, confidences):
    """Return anchor point and reference distance for a glasses overlay.

    The anchor is the midpoint of the left eye and right eye.

    Returns:
        (anchor_x, anchor_y, ref_distance, avg_confidence) or None.
    """
    lx, ly = keypoints[KP_LEFT_EYE]
    rx, ry = keypoints[KP_RIGHT_EYE]
    cl, cr = confidences[KP_LEFT_EYE], confidences[KP_RIGHT_EYE]

    if cl < 0.1 or cr < 0.1:
        return None

    mx = (lx + rx) / 2.0
    my = (ly + ry) / 2.0
    dist = np.hypot(rx - lx, ry - ly)

    return mx, my, dist, (cl + cr) / 2.0


def get_anchor_necklace(keypoints, confidences):
    """Return anchor point and reference distance for a necklace overlay.

    The anchor is the midpoint of the left shoulder and right shoulder.

    Returns:
        (anchor_x, anchor_y, ref_distance, avg_confidence) or None.
    """
    lx, ly = keypoints[KP_LEFT_SHOULDER]
    rx, ry = keypoints[KP_RIGHT_SHOULDER]
    cl, cr = confidences[KP_LEFT_SHOULDER], confidences[KP_RIGHT_SHOULDER]

    if cl < 0.1 or cr < 0.1:
        return None

    mx = (lx + rx) / 2.0
    my = (ly + ry) / 2.0
    dist = np.hypot(rx - lx, ry - ly)

    return mx, my, dist, (cl + cr) / 2.0


ANCHOR_FUNCS = {
    "hat": get_anchor_hat,
    "glasses": get_anchor_glasses,
    "necklace": get_anchor_necklace,
}

# ---------------------------------------------------------------------------
# Temporal smoothing
# ---------------------------------------------------------------------------


def smooth_position(accessory_type, x, y):
    """Apply exponential moving average to reduce inter-frame jitter.

    Maintains a running weighted average per accessory type.  On the first
    frame the raw position is used directly.

    Args:
        accessory_type: One of 'hat', 'glasses', 'necklace'.
        x: Raw anchor x.
        y: Raw anchor y.

    Returns:
        (smoothed_x, smoothed_y)
    """
    prev = _smooth_positions.get(accessory_type)
    if prev is None:
        _smooth_positions[accessory_type] = (x, y)
        return x, y

    sx = _EMA_ALPHA * x + (1 - _EMA_ALPHA) * prev[0]
    sy = _EMA_ALPHA * y + (1 - _EMA_ALPHA) * prev[1]
    _smooth_positions[accessory_type] = (sx, sy)
    return sx, sy


# ---------------------------------------------------------------------------
# Alpha-blend overlay
# ---------------------------------------------------------------------------


def overlay_image(frame, png_path, anchor_x, anchor_y, scale_ref_dist):
    """Alpha-blend a PNG accessory onto *frame* at the given anchor point.

    The PNG is resized so that its width matches ``scale_ref_dist * 2``
    (i.e. the accessory spans roughly twice the keypoint reference distance),
    preserving aspect ratio.  The alpha channel of the PNG controls blending.

    Args:
        frame:          BGR numpy array (modified in-place).
        png_path:       Path to a 4-channel BGRA PNG file.
        anchor_x:       Centre x of the placement.
        anchor_y:       Centre y of the placement.
        scale_ref_dist: Reference distance (e.g. inter-ear px) used to size
                        the overlay.

    Returns:
        The modified frame (same reference as input).
    """
    overlay = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
    if overlay is None:
        return frame

    # Ensure 4 channels
    if overlay.shape[2] == 3:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2BGRA)

    # Target width is twice the reference distance
    target_w = int(scale_ref_dist * 2)
    if target_w <= 0:
        return frame
    h, w = overlay.shape[:2]
    aspect = h / w
    target_h = int(target_w * aspect)
    if target_h <= 0:
        return frame

    overlay = cv2.resize(overlay, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Top-left corner so the anchor sits at centre of the overlay
    x1 = int(anchor_x - target_w / 2)
    y1 = int(anchor_y - target_h / 2)
    x2 = x1 + target_w
    y2 = y1 + target_h

    # Clamp to frame boundaries
    fh, fw = frame.shape[:2]
    ox1 = max(x1, 0)
    oy1 = max(y1, 0)
    ox2 = min(x2, fw)
    oy2 = min(y2, fh)

    if ox1 >= ox2 or oy1 >= oy2:
        return frame

    # Corresponding region inside the overlay image
    ovx1 = ox1 - x1
    ovy1 = oy1 - y1
    ovx2 = ovx1 + (ox2 - ox1)
    ovy2 = ovy1 + (oy2 - oy1)

    overlay_crop = overlay[ovy1:ovy2, ovx1:ovx2]
    alpha = overlay_crop[:, :, 3].astype(np.float32) / 255.0
    inv_alpha = 1.0 - alpha

    roi = frame[oy1:oy2, ox1:ox2]
    for c in range(3):
        roi[:, :, c] = (alpha * overlay_crop[:, :, c]
                        + inv_alpha * roi[:, :, c]).astype(np.uint8)
    frame[oy1:oy2, ox1:ox2] = roi
    return frame


# ---------------------------------------------------------------------------
# Confidence indicator
# ---------------------------------------------------------------------------


def draw_confidence(frame, confidence, label, x, y):
    """Draw a colour-coded confidence badge near an accessory anchor.

    Colour thresholds:
        green  — confidence > 0.7
        yellow — confidence > 0.4
        red    — otherwise

    Args:
        frame:      BGR numpy array (modified in-place).
        confidence: Float in [0, 1].
        label:      Accessory name shown next to the badge.
        x:          Badge x position.
        y:          Badge y position.
    """
    if confidence > 0.7:
        colour = (0, 255, 0)      # green
    elif confidence > 0.4:
        colour = (0, 255, 255)    # yellow
    else:
        colour = (0, 0, 255)      # red

    text = f"{label}: {confidence:.2f}"
    cv2.putText(frame, text, (int(x), int(y)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main per-frame processing
# ---------------------------------------------------------------------------


def process_frame(frame):
    """Run YOLOv8 pose estimation, overlay selected accessories, and return
    the annotated frame.

    Steps performed each call:
        1. Run YOLO pose model on the frame (single-person, CUDA if available).
        2. Extract keypoints and per-keypoint confidences.
        3. For each active accessory in ``selected_accessories``:
           a. Compute the anchor point via the appropriate mapping function.
           b. Apply temporal smoothing to the anchor.
           c. Alpha-blend the accessory PNG onto the frame.
           d. Draw a confidence indicator badge.

    Args:
        frame: BGR numpy array from the webcam.

    Returns:
        The frame with all overlays applied.
    """
    results = model(frame, verbose=False)

    if not results or len(results[0].keypoints) == 0:
        return frame

    kp_data = results[0].keypoints
    # shape: (num_persons, 17, 2) for xy, (num_persons, 17) for conf
    kp_xy = kp_data.xy.cpu().numpy()
    kp_conf = kp_data.conf.cpu().numpy()

    if kp_xy.shape[0] == 0:
        return frame

    # Use the first detected person
    keypoints = kp_xy[0]       # (17, 2)
    confidences = kp_conf[0]   # (17,)

    badge_y_offset = 20  # vertical spacing for stacked badges

    for idx, (acc_type, png_path) in enumerate(selected_accessories.items()):
        if png_path is None:
            continue

        anchor_func = ANCHOR_FUNCS.get(acc_type)
        if anchor_func is None:
            continue

        result = anchor_func(keypoints, confidences)
        if result is None:
            continue

        ax, ay, ref_dist, avg_conf = result

        # Temporal smoothing
        ax, ay = smooth_position(acc_type, ax, ay)

        # Overlay the accessory
        overlay_image(frame, png_path, ax, ay, ref_dist)

        # Confidence badge in the top-left corner
        draw_confidence(frame, avg_conf, acc_type,
                        10, 25 + idx * badge_y_offset)

    return frame


# ---------------------------------------------------------------------------
# MJPEG streaming generator
# ---------------------------------------------------------------------------


def generate_frames():
    """Yield MJPEG frames from the webcam with accessory overlays applied.

    Each frame is read from the global ``cap``, processed through
    ``process_frame``, JPEG-encoded, and yielded as a multipart HTTP chunk.
    The latest processed frame is also stored under ``_latest_frame`` so the
    snapshot endpoint can capture it.
    """
    global _latest_frame

    while True:
        success, frame = cap.read()
        if not success:
            continue

        frame = process_frame(frame)

        with _frame_lock:
            _latest_frame = frame.copy()

        _, buffer = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------


@app.route("/")
def index():
    """Serve the main UI page."""
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """Return a multipart MJPEG stream of processed webcam frames."""
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/accessories")
def list_accessories():
    """Return a JSON object listing available accessory files by category.

    Scans each subdirectory under ``accessories/`` and returns filenames that
    end with ``.png`` (case-insensitive).

    Response format::

        {
          "hat":      ["cowboy.png", "tophat.png"],
          "glasses":  ["aviator.png"],
          "necklace": ["gold_chain.png"]
        }
    """
    base = "accessories"
    result = {}
    for category in ("hats", "glasses", "necklaces"):
        folder = os.path.join(base, category)
        if os.path.isdir(folder):
            files = [f for f in sorted(os.listdir(folder))
                     if f.lower().endswith(".png")]
        else:
            files = []
        # Map folder names to singular keys used in selected_accessories
        key = category.rstrip("s") if category != "glasses" else "glasses"
        result[key] = files
    return jsonify(result)


@app.route("/select", methods=["POST"])
def select_accessory():
    """Select or deselect an accessory.

    Expects a JSON body::

        {"category": "hat"|"glasses"|"necklace", "filename": "item.png"}

    If the same accessory is already selected it is deselected (toggled off).

    Returns the current state of ``selected_accessories``.
    """
    data = request.get_json(force=True)
    category = data.get("category")
    filename = data.get("filename")

    if category not in selected_accessories:
        return jsonify({"error": "Invalid category"}), 400

    # Map category to its folder name
    folder_map = {"hat": "hats", "glasses": "glasses", "necklace": "necklaces"}
    full_path = os.path.join("accessories", folder_map[category], filename)

    if not os.path.isfile(full_path):
        return jsonify({"error": "File not found"}), 404

    # Toggle: deselect if the same file is already active
    if selected_accessories[category] == full_path:
        selected_accessories[category] = None
    else:
        selected_accessories[category] = full_path

    return jsonify(selected_accessories)


@app.route("/snapshot", methods=["POST"])
def take_snapshot():
    """Save the latest processed frame as a JPEG in the ``snapshots/`` folder.

    The filename is a UTC timestamp (``YYYYMMDD_HHMMSS.jpg``).

    Returns::

        {"filename": "20260101_143022.jpg"}
    """
    with _frame_lock:
        frame = _latest_frame

    if frame is None:
        return jsonify({"error": "No frame available yet"}), 503

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}.jpg"
    filepath = os.path.join("snapshots", filename)
    cv2.imwrite(filepath, frame)

    return jsonify({"filename": filename})


@app.route("/snapshots/<filename>")
def serve_snapshot(filename):
    """Serve a previously saved snapshot image."""
    return send_from_directory("snapshots", filename)


@app.route("/snapshots-list")
def list_snapshots():
    """Return a JSON list of snapshot filenames, newest first."""
    files = sorted(
        [f for f in os.listdir("snapshots") if f.lower().endswith(".jpg")],
        reverse=True,
    )
    return jsonify(files)


@app.route("/accessories/<category>/<filename>")
def serve_accessory(category, filename):
    """Serve an accessory image from the accessories folder."""
    return send_from_directory(os.path.join("accessories", category), filename)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
