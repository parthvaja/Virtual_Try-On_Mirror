"""
Virtual Try-On Mirror

Real-time accessory overlay using MediaPipe FaceLandmarker for precise
facial landmark detection (478 points with iris refinement).  Runs a Flask
web server with MJPEG streaming.
"""

import math
import os
import threading
import urllib.request
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp
from flask import (Flask, Response, jsonify, render_template,
                   request, send_from_directory)

# ---------------------------------------------------------------------------
# Flask application
# ---------------------------------------------------------------------------

app = Flask(__name__)
os.makedirs("snapshots", exist_ok=True)

# ---------------------------------------------------------------------------
# MediaPipe FaceLandmarker (Tasks API)
# ---------------------------------------------------------------------------

_MODEL_PATH = "face_landmarker.task"
_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
              "face_landmarker/face_landmarker/float16/latest/"
              "face_landmarker.task")

if not os.path.exists(_MODEL_PATH):
    print(f"Downloading {_MODEL_PATH} ...")
    urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
    print("Done.")

_base_options = mp.tasks.BaseOptions(model_asset_path=_MODEL_PATH)
_landmarker_options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=_base_options,
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
face_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
    _landmarker_options
)
_frame_ts = 0  # monotonic timestamp for VIDEO mode

# ---------------------------------------------------------------------------
# Webcam
# ---------------------------------------------------------------------------

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ---------------------------------------------------------------------------
# FaceMesh landmark indices
# ---------------------------------------------------------------------------

LM_FOREHEAD = 10
LM_LEFT_EYE_OUTER = 33
LM_RIGHT_EYE_OUTER = 263
LM_LEFT_EYE_INNER = 133
LM_RIGHT_EYE_INNER = 362
LM_NOSE_TIP = 1
LM_CHIN = 152
LM_LEFT_EAR = 234
LM_RIGHT_EAR = 454
LM_LEFT_EYEBROW_OUTER = 70
LM_RIGHT_EYEBROW_OUTER = 300
LM_JAW_LEFT = 172
LM_JAW_RIGHT = 397
LM_LEFT_MOUTH = 61
LM_RIGHT_MOUTH = 291
LM_LEFT_IRIS = 468
LM_RIGHT_IRIS = 473

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

selected_accessories = {
    "hat": None,
    "glasses": None,
    "necklace": None,
}

_latest_frame = None
_frame_lock = threading.Lock()

# Temporal smoothing
_smooth_positions = {}
_EMA_ALPHA = 0.3

# ---------------------------------------------------------------------------
# 3D model points for head pose estimation (solvePnP)
# ---------------------------------------------------------------------------

_MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),            # Nose tip (1)
    (0.0, -330.0, -65.0),       # Chin (152)
    (-225.0, 170.0, -135.0),    # Left eye outer (33)
    (225.0, 170.0, -135.0),     # Right eye outer (263)
    (-150.0, -150.0, -125.0),   # Left mouth corner (61)
    (150.0, -150.0, -125.0),    # Right mouth corner (291)
], dtype=np.float64)

_POSE_LANDMARKS = [LM_NOSE_TIP, LM_CHIN, LM_LEFT_EYE_OUTER,
                   LM_RIGHT_EYE_OUTER, LM_LEFT_MOUTH, LM_RIGHT_MOUTH]

# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def get_landmark_px(landmarks, idx, w, h):
    """Convert a normalized FaceMesh landmark to pixel coordinates."""
    lm = landmarks[idx]
    return int(lm.x * w), int(lm.y * h)


def smooth_point(key, x, y):
    """Apply exponential moving average to reduce landmark jitter.

    On the first call for a given *key* the raw position is returned.
    Subsequent calls blend the new position with the previous smoothed value.
    """
    prev = _smooth_positions.get(key)
    if prev is None:
        _smooth_positions[key] = (float(x), float(y))
        return x, y
    sx = _EMA_ALPHA * x + (1 - _EMA_ALPHA) * prev[0]
    sy = _EMA_ALPHA * y + (1 - _EMA_ALPHA) * prev[1]
    _smooth_positions[key] = (sx, sy)
    return int(sx), int(sy)


# ---------------------------------------------------------------------------
# Confidence scoring
# ---------------------------------------------------------------------------


def compute_confidence(landmarks, w, h):
    """Estimate detection quality from face size relative to frame width."""
    left_ear = get_landmark_px(landmarks, LM_LEFT_EAR, w, h)
    right_ear = get_landmark_px(landmarks, LM_RIGHT_EAR, w, h)
    face_width = np.hypot(right_ear[0] - left_ear[0],
                          right_ear[1] - left_ear[1])
    ratio = face_width / w
    return min(1.0, max(0.2, ratio * 2.5))


def draw_confidence(frame, confidence):
    """Draw a colour-coded confidence bar in the top-left corner."""
    if confidence > 0.7:
        colour = (0, 220, 0)
    elif confidence > 0.4:
        colour = (0, 220, 220)
    else:
        colour = (0, 0, 220)

    bar_w = int(80 * confidence)
    cv2.rectangle(frame, (10, 10), (10 + bar_w, 22), colour, -1)
    cv2.rectangle(frame, (10, 10), (90, 22), (100, 100, 100), 1)
    cv2.putText(frame, f"{confidence:.0%}", (95, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Head pose estimation
# ---------------------------------------------------------------------------


def estimate_head_pose(landmarks, w, h):
    """Estimate head roll angle in degrees using solvePnP.

    Uses six stable landmarks (nose, chin, eye corners, mouth corners) to
    fit a 3D head model.  Returns the roll component — positive means the
    head is tilted to the right.
    """
    image_points = np.array([
        get_landmark_px(landmarks, idx, w, h)
        for idx in _POSE_LANDMARKS
    ], dtype=np.float64)

    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1],
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))

    success, rvec, _ = cv2.solvePnP(
        _MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return 0.0

    rmat, _ = cv2.Rodrigues(rvec)
    roll = math.atan2(rmat[1, 0], rmat[0, 0])
    return math.degrees(roll)


# ---------------------------------------------------------------------------
# Accessory anchoring
# ---------------------------------------------------------------------------


def get_hat_anchor(landmarks, w, h):
    """Compute hat placement from forehead and ear landmarks.

    Bottom edge of the hat sits between the forehead top and the eyebrow
    midpoint.  Width spans 1.6x the ear-to-ear distance.
    """
    forehead = get_landmark_px(landmarks, LM_FOREHEAD, w, h)
    left_ear = get_landmark_px(landmarks, LM_LEFT_EAR, w, h)
    right_ear = get_landmark_px(landmarks, LM_RIGHT_EAR, w, h)
    left_brow = get_landmark_px(landmarks, LM_LEFT_EYEBROW_OUTER, w, h)
    right_brow = get_landmark_px(landmarks, LM_RIGHT_EYEBROW_OUTER, w, h)

    anchor_x = (left_ear[0] + right_ear[0]) // 2
    brow_mid_y = (left_brow[1] + right_brow[1]) // 2
    anchor_y = (forehead[1] + brow_mid_y) // 2

    ear_dist = np.hypot(right_ear[0] - left_ear[0],
                        right_ear[1] - left_ear[1])
    target_w = ear_dist * 1.6

    return anchor_x, anchor_y, target_w


def get_glasses_anchor(landmarks, w, h):
    """Compute glasses placement from eye outer corner landmarks.

    Centred on the midpoint of outer eye corners.  Width spans 1.3x the
    inter-eye distance.
    """
    left_eye = get_landmark_px(landmarks, LM_LEFT_EYE_OUTER, w, h)
    right_eye = get_landmark_px(landmarks, LM_RIGHT_EYE_OUTER, w, h)

    anchor_x = (left_eye[0] + right_eye[0]) // 2
    anchor_y = (left_eye[1] + right_eye[1]) // 2

    eye_dist = np.hypot(right_eye[0] - left_eye[0],
                        right_eye[1] - left_eye[1])
    target_w = eye_dist * 1.3

    return anchor_x, anchor_y, target_w


def get_necklace_anchor(landmarks, w, h):
    """Compute necklace placement from jaw landmarks.

    Positioned at the jaw midpoint shifted down by 15 % of the total face
    height.  Width spans 1.2x the jaw distance.
    """
    jaw_left = get_landmark_px(landmarks, LM_JAW_LEFT, w, h)
    jaw_right = get_landmark_px(landmarks, LM_JAW_RIGHT, w, h)
    forehead = get_landmark_px(landmarks, LM_FOREHEAD, w, h)
    chin = get_landmark_px(landmarks, LM_CHIN, w, h)

    anchor_x = (jaw_left[0] + jaw_right[0]) // 2
    mid_y = (jaw_left[1] + jaw_right[1]) // 2

    face_height = np.hypot(chin[0] - forehead[0], chin[1] - forehead[1])
    anchor_y = mid_y + int(face_height * 0.15)

    jaw_dist = np.hypot(jaw_right[0] - jaw_left[0],
                        jaw_right[1] - jaw_left[1])
    target_w = jaw_dist * 1.2

    return anchor_x, anchor_y, target_w


ANCHOR_FUNCS = {
    "hat": get_hat_anchor,
    "glasses": get_glasses_anchor,
    "necklace": get_necklace_anchor,
}

ACCESSORY_CONFIG = {
    "hat":      {"align": "bottom"},
    "glasses":  {"align": "center"},
    "necklace": {"align": "center"},
}


# ---------------------------------------------------------------------------
# Overlay rendering
# ---------------------------------------------------------------------------


def overlay_image(frame, png_path, anchor_x, anchor_y, target_width,
                  roll_deg=0.0, align="center"):
    """Alpha-blend a PNG accessory onto the frame with optional rotation.

    The overlay is resized to *target_width* (aspect ratio preserved),
    rotated by the head roll angle, and composited using its alpha channel.
    *align* controls vertical placement: ``"center"`` for glasses/necklaces,
    ``"bottom"`` for hats (bottom edge at the anchor).
    """
    overlay = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
    if overlay is None:
        return frame

    if overlay.shape[2] == 3:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2BGRA)

    target_w = max(1, int(target_width))
    oh, ow = overlay.shape[:2]
    target_h = max(1, int(target_w * oh / ow))
    overlay = cv2.resize(overlay, (target_w, target_h),
                         interpolation=cv2.INTER_AREA)

    # Rotate overlay to match head tilt
    if abs(roll_deg) > 1.0:
        center = (target_w // 2, target_h // 2)
        M = cv2.getRotationMatrix2D(center, -roll_deg, 1.0)
        cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
        new_w = int(target_h * sin_a + target_w * cos_a)
        new_h = int(target_h * cos_a + target_w * sin_a)
        M[0, 2] += (new_w - target_w) / 2
        M[1, 2] += (new_h - target_h) / 2
        overlay = cv2.warpAffine(overlay, M, (new_w, new_h),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0, 0))
        target_w, target_h = new_w, new_h

    x1 = int(anchor_x - target_w / 2)
    if align == "bottom":
        y1 = int(anchor_y - target_h)
    else:
        y1 = int(anchor_y - target_h / 2)

    x2, y2 = x1 + target_w, y1 + target_h

    fh, fw = frame.shape[:2]
    ox1, oy1 = max(x1, 0), max(y1, 0)
    ox2, oy2 = min(x2, fw), min(y2, fh)

    if ox1 >= ox2 or oy1 >= oy2:
        return frame

    ovx1, ovy1 = ox1 - x1, oy1 - y1
    ovx2 = ovx1 + (ox2 - ox1)
    ovy2 = ovy1 + (oy2 - oy1)

    crop = overlay[ovy1:ovy2, ovx1:ovx2]
    alpha = crop[:, :, 3].astype(np.float32) / 255.0
    inv_alpha = 1.0 - alpha

    roi = frame[oy1:oy2, ox1:ox2]
    for c in range(3):
        roi[:, :, c] = (alpha * crop[:, :, c]
                        + inv_alpha * roi[:, :, c]).astype(np.uint8)
    frame[oy1:oy2, ox1:ox2] = roi
    return frame


# ---------------------------------------------------------------------------
# Frame processing
# ---------------------------------------------------------------------------


def process_frame(frame):
    """Run FaceLandmarker detection, overlay accessories, return processed frame."""
    global _frame_ts
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    _frame_ts += 33  # ~30 fps increments
    results = face_landmarker.detect_for_video(mp_image, _frame_ts)

    if not results.face_landmarks:
        return frame

    landmarks = results.face_landmarks[0]

    roll = estimate_head_pose(landmarks, w, h)
    confidence = compute_confidence(landmarks, w, h)

    for acc_type, png_path in selected_accessories.items():
        if png_path is None:
            continue
        anchor_func = ANCHOR_FUNCS.get(acc_type)
        if anchor_func is None:
            continue
        ax, ay, target_w = anchor_func(landmarks, w, h)
        ax, ay = smooth_point(acc_type, ax, ay)
        cfg = ACCESSORY_CONFIG[acc_type]
        overlay_image(frame, png_path, ax, ay, target_w,
                      roll_deg=roll, align=cfg["align"])

    draw_confidence(frame, confidence)
    return frame


# ---------------------------------------------------------------------------
# MJPEG streaming
# ---------------------------------------------------------------------------


def generate_frames():
    """Yield MJPEG frames from the webcam."""
    global _latest_frame
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = process_frame(frame)
        with _frame_lock:
            _latest_frame = frame.copy()
        _, buf = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/accessories")
def list_accessories():
    base = "accessories"
    result = {}
    for category in ("hats", "glasses", "necklaces"):
        folder = os.path.join(base, category)
        if os.path.isdir(folder):
            files = sorted(f for f in os.listdir(folder)
                           if f.lower().endswith(".png"))
        else:
            files = []
        key = category.rstrip("s") if category != "glasses" else "glasses"
        result[key] = files
    return jsonify(result)


@app.route("/accessories/<category>/<filename>")
def serve_accessory(category, filename):
    return send_from_directory(os.path.join("accessories", category), filename)


@app.route("/select", methods=["POST"])
def select_accessory():
    data = request.get_json(force=True)
    category = data.get("category")
    filename = data.get("filename")

    if category not in selected_accessories:
        return jsonify({"error": "invalid category"}), 400

    folder_map = {"hat": "hats", "glasses": "glasses", "necklace": "necklaces"}
    full_path = os.path.join("accessories", folder_map[category], filename)

    if not os.path.isfile(full_path):
        return jsonify({"error": "file not found"}), 404

    if selected_accessories[category] == full_path:
        selected_accessories[category] = None
    else:
        selected_accessories[category] = full_path

    return jsonify(selected_accessories)


@app.route("/snapshot", methods=["POST"])
def take_snapshot():
    with _frame_lock:
        frame = _latest_frame
    if frame is None:
        return jsonify({"error": "no frame available"}), 503

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filename = f"{ts}.jpg"
    cv2.imwrite(os.path.join("snapshots", filename), frame)
    return jsonify({"filename": filename})


@app.route("/snapshots/<filename>")
def serve_snapshot(filename):
    return send_from_directory("snapshots", filename)


@app.route("/snapshots-list")
def list_snapshots():
    files = sorted(
        (f for f in os.listdir("snapshots") if f.lower().endswith(".jpg")),
        reverse=True,
    )
    return jsonify(files)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
