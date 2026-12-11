"""
Virtual Try-On Mirror

Real-time accessory overlay using MediaPipe FaceMesh for precise facial
landmark detection. Runs a Flask web server with MJPEG streaming.
"""

import os
import threading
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
# MediaPipe FaceMesh
# ---------------------------------------------------------------------------

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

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

# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def get_landmark_px(landmarks, idx, w, h):
    """Convert a normalized FaceMesh landmark to pixel coordinates."""
    lm = landmarks[idx]
    return int(lm.x * w), int(lm.y * h)


# ---------------------------------------------------------------------------
# Frame processing
# ---------------------------------------------------------------------------


def process_frame(frame):
    """Run FaceMesh detection and return the processed frame."""
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return frame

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
