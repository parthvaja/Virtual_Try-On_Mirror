"""
Automated positioning test for the Virtual Try-On Mirror.

Downloads diverse face images, runs MediaPipe FaceLandmarker, overlays
each accessory type, and saves annotated output images to test_output/.
Prints landmark coordinates and confidence for verification.
"""

import math
import os
import sys
import urllib.request

import cv2
import numpy as np
import mediapipe as mp

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OUTPUT_DIR = "test_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH = "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "face_landmarker/face_landmarker/float16/latest/"
             "face_landmarker.task")

# Test images: (filename, url, description)
TEST_IMAGES = [
    ("front_facing.jpg",
     "https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d"
     "?w=640&h=480&fit=crop&crop=face",
     "front-facing portrait"),
    ("tilted_head.jpg",
     "https://images.unsplash.com/photo-1534528741775-53994a69daeb"
     "?w=640&h=480&fit=crop&crop=face",
     "slightly tilted head"),
    ("with_glasses.jpg",
     "https://images.unsplash.com/photo-1494790108377-be9c29b29330"
     "?w=640&h=480&fit=crop&crop=face",
     "person (glasses overlay test)"),
    ("looking_side.jpg",
     "https://images.unsplash.com/photo-1500648767791-00dcc994a43e"
     "?w=640&h=480&fit=crop&crop=face",
     "slightly to the side"),
]

# Accessories to test (category, file, align)
ACCESSORIES = [
    ("hat", "accessories/hats/cowboy_hat.png", "bottom"),
    ("glasses", "accessories/glasses/aviator.png", "center"),
    ("necklace", "accessories/necklaces/pendant.png", "center"),
]

# Landmark indices
LM_FOREHEAD = 10
LM_LEFT_EYE_OUTER = 33
LM_RIGHT_EYE_OUTER = 263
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

_MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0),
], dtype=np.float64)

_POSE_LM_IDS = [LM_NOSE_TIP, LM_CHIN, LM_LEFT_EYE_OUTER,
                LM_RIGHT_EYE_OUTER, LM_LEFT_MOUTH, LM_RIGHT_MOUTH]


# ---------------------------------------------------------------------------
# Standalone overlay and anchor functions (mirrors backend logic)
# ---------------------------------------------------------------------------

def get_lm(landmarks, idx, w, h):
    lm = landmarks[idx]
    return int(lm.x * w), int(lm.y * h)


def estimate_roll(landmarks, w, h):
    pts = np.array([get_lm(landmarks, i, w, h)
                    for i in _POSE_LM_IDS], dtype=np.float64)
    fl = w
    cam = np.array([[fl, 0, w / 2], [0, fl, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(_MODEL_POINTS_3D, pts, cam,
                                np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    return math.degrees(math.atan2(rmat[1, 0], rmat[0, 0]))


def get_hat_anchor(landmarks, w, h):
    fh = get_lm(landmarks, LM_FOREHEAD, w, h)
    le = get_lm(landmarks, LM_LEFT_EAR, w, h)
    re = get_lm(landmarks, LM_RIGHT_EAR, w, h)
    lb = get_lm(landmarks, LM_LEFT_EYEBROW_OUTER, w, h)
    rb = get_lm(landmarks, LM_RIGHT_EYEBROW_OUTER, w, h)
    ax = (le[0] + re[0]) // 2
    by = (lb[1] + rb[1]) // 2
    ay = (fh[1] + by) // 2
    dist = np.hypot(re[0] - le[0], re[1] - le[1])
    return ax, ay, dist * 1.6


def get_glasses_anchor(landmarks, w, h):
    le = get_lm(landmarks, LM_LEFT_EYE_OUTER, w, h)
    re = get_lm(landmarks, LM_RIGHT_EYE_OUTER, w, h)
    ax = (le[0] + re[0]) // 2
    ay = (le[1] + re[1]) // 2
    dist = np.hypot(re[0] - le[0], re[1] - le[1])
    return ax, ay, dist * 1.3


def get_necklace_anchor(landmarks, w, h):
    jl = get_lm(landmarks, LM_JAW_LEFT, w, h)
    jr = get_lm(landmarks, LM_JAW_RIGHT, w, h)
    fh = get_lm(landmarks, LM_FOREHEAD, w, h)
    ch = get_lm(landmarks, LM_CHIN, w, h)
    ax = (jl[0] + jr[0]) // 2
    my = (jl[1] + jr[1]) // 2
    face_h = np.hypot(ch[0] - fh[0], ch[1] - fh[1])
    ay = my + int(face_h * 0.15)
    jd = np.hypot(jr[0] - jl[0], jr[1] - jl[1])
    return ax, ay, jd * 1.2


ANCHOR_FN = {"hat": get_hat_anchor, "glasses": get_glasses_anchor,
             "necklace": get_necklace_anchor}


def overlay_image(frame, png_path, ax, ay, tw, roll=0.0, align="center"):
    ov = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
    if ov is None:
        return frame
    if ov.shape[2] == 3:
        ov = cv2.cvtColor(ov, cv2.COLOR_BGR2BGRA)

    tw = max(1, int(tw))
    oh, ow = ov.shape[:2]
    th = max(1, int(tw * oh / ow))
    ov = cv2.resize(ov, (tw, th), interpolation=cv2.INTER_AREA)

    if abs(roll) > 1.0:
        ctr = (tw // 2, th // 2)
        M = cv2.getRotationMatrix2D(ctr, -roll, 1.0)
        ca, sa = abs(M[0, 0]), abs(M[0, 1])
        nw = int(th * sa + tw * ca)
        nh = int(th * ca + tw * sa)
        M[0, 2] += (nw - tw) / 2
        M[1, 2] += (nh - th) / 2
        ov = cv2.warpAffine(ov, M, (nw, nh), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        tw, th = nw, nh

    x1 = int(ax - tw / 2)
    y1 = int(ay - th) if align == "bottom" else int(ay - th / 2)
    x2, y2 = x1 + tw, y1 + th

    fh, fw = frame.shape[:2]
    ox1, oy1 = max(x1, 0), max(y1, 0)
    ox2, oy2 = min(x2, fw), min(y2, fh)
    if ox1 >= ox2 or oy1 >= oy2:
        return frame

    sx, sy = ox1 - x1, oy1 - y1
    crop = ov[sy:sy + (oy2 - oy1), sx:sx + (ox2 - ox1)]
    alpha = crop[:, :, 3].astype(np.float32) / 255.0
    inv = 1.0 - alpha
    roi = frame[oy1:oy2, ox1:ox2]
    for c in range(3):
        roi[:, :, c] = (alpha * crop[:, :, c] + inv * roi[:, :, c]).astype(np.uint8)
    frame[oy1:oy2, ox1:ox2] = roi
    return frame


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def download(url, path):
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; rv:109.0)"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            with open(path, "wb") as f:
                f.write(resp.read())
        return True
    except Exception as e:
        print(f"  [WARN] download failed: {e}")
        return False


def generate_synthetic_face(path, w=640, h=480):
    """Simple synthetic face as fallback if downloads fail."""
    img = np.full((h, w, 3), 200, dtype=np.uint8)
    cx, cy = w // 2, h // 2
    cv2.ellipse(img, (cx, cy), (100, 130), 0, 0, 360, (180, 150, 130), -1)
    cv2.circle(img, (cx - 35, cy - 20), 12, (60, 40, 30), -1)
    cv2.circle(img, (cx + 35, cy - 20), 12, (60, 40, 30), -1)
    cv2.circle(img, (cx - 35, cy - 20), 5, (255, 255, 255), -1)
    cv2.circle(img, (cx + 35, cy - 20), 5, (255, 255, 255), -1)
    cv2.line(img, (cx, cy - 5), (cx - 8, cy + 15), (150, 120, 100), 2)
    cv2.ellipse(img, (cx, cy + 35), (25, 10), 0, 0, 180, (140, 80, 70), 2)
    cv2.imwrite(path, img)


# ---------------------------------------------------------------------------
# Main test
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Virtual Try-On Mirror - Automated Positioning Test")
    print("=" * 60)

    # Download model if needed
    if not os.path.exists(MODEL_PATH):
        print(f"\nDownloading {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done.")

    # Initialise FaceLandmarker in IMAGE mode for static photos
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )
    landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    # Download test images
    print("\n[1/3] Downloading test images...")
    image_paths = []
    for filename, url, desc in TEST_IMAGES:
        path = os.path.join(OUTPUT_DIR, filename)
        print(f"  {desc}: ", end="", flush=True)
        if download(url, path):
            test = cv2.imread(path)
            if test is not None:
                print(f"OK ({test.shape[1]}x{test.shape[0]})")
                image_paths.append((filename, desc, path))
            else:
                print("invalid, using synthetic")
                generate_synthetic_face(path)
                image_paths.append((filename, desc + " (synthetic)", path))
        else:
            print("using synthetic fallback")
            generate_synthetic_face(path)
            image_paths.append((filename, desc + " (synthetic)", path))

    if not image_paths:
        print("ERROR: No test images available.")
        sys.exit(1)

    # Process each image
    print(f"\n[2/3] Running FaceLandmarker + overlay on {len(image_paths)} images...")
    results_summary = []

    for img_name, desc, img_path in image_paths:
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"  SKIP {img_name}: could not read")
            continue

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        print(f"\n  --- {img_name} ({desc}) ---")

        if not result.face_landmarks:
            print("  NO FACE DETECTED")
            cv2.putText(frame, "NO FACE DETECTED", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"result_{img_name}"), frame)
            results_summary.append((img_name, False, 0, 0))
            continue

        landmarks = result.face_landmarks[0]
        roll = estimate_roll(landmarks, w, h)

        # Key landmarks
        forehead = get_lm(landmarks, LM_FOREHEAD, w, h)
        nose = get_lm(landmarks, LM_NOSE_TIP, w, h)
        chin = get_lm(landmarks, LM_CHIN, w, h)
        l_ear = get_lm(landmarks, LM_LEFT_EAR, w, h)
        r_ear = get_lm(landmarks, LM_RIGHT_EAR, w, h)
        l_eye = get_lm(landmarks, LM_LEFT_EYE_OUTER, w, h)
        r_eye = get_lm(landmarks, LM_RIGHT_EYE_OUTER, w, h)
        face_w = np.hypot(r_ear[0] - l_ear[0], r_ear[1] - l_ear[1])
        confidence = min(1.0, max(0.2, (face_w / w) * 2.5))

        print(f"  Confidence:  {confidence:.2f}")
        print(f"  Head roll:   {roll:.1f} deg")
        print(f"  Forehead:    {forehead}")
        print(f"  Nose tip:    {nose}")
        print(f"  Chin:        {chin}")
        print(f"  Left ear:    {l_ear}  Right ear: {r_ear}")
        print(f"  Left eye:    {l_eye}  Right eye: {r_eye}")
        print(f"  Face width:  {face_w:.0f} px")

        results_summary.append((img_name, True, confidence, roll))

        # Overlay each accessory individually
        for cat, acc_path, align in ACCESSORIES:
            test_frame = frame.copy()
            fn = ANCHOR_FN[cat]
            ax, ay, tw = fn(landmarks, w, h)
            overlay_image(test_frame, acc_path, ax, ay, tw, roll=roll, align=align)

            cv2.circle(test_frame, (ax, ay), 4, (0, 255, 0), -1)
            label = f"{cat} | conf={confidence:.2f} roll={roll:.1f}"
            cv2.putText(test_frame, label, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            out_name = f"result_{cat}_{img_name}"
            cv2.imwrite(os.path.join(OUTPUT_DIR, out_name), test_frame)
            print(f"  -> saved {out_name}  (anchor={ax},{ay} width={tw:.0f})")

        # Combined overlay
        combined = frame.copy()
        for cat, acc_path, align in ACCESSORIES:
            fn = ANCHOR_FN[cat]
            ax, ay, tw = fn(landmarks, w, h)
            overlay_image(combined, acc_path, ax, ay, tw, roll=roll, align=align)
        cv2.putText(combined, f"ALL | conf={confidence:.2f} roll={roll:.1f}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        out_name = f"result_all_{img_name}"
        cv2.imwrite(os.path.join(OUTPUT_DIR, out_name), combined)
        print(f"  -> saved {out_name}")

    # Summary
    print("\n" + "=" * 60)
    print("[3/3] Summary")
    print("=" * 60)
    for name, detected, conf, roll in results_summary:
        status = f"conf={conf:.2f} roll={roll:.1f}" if detected else "NO FACE"
        print(f"  {name:25s}  {status}")

    total = len(results_summary)
    detected = sum(1 for _, d, _, _ in results_summary if d)
    print(f"\n  Detected: {detected}/{total}")
    print(f"  Output:   {OUTPUT_DIR}/")
    print("  Done.")

    landmarker.close()


if __name__ == "__main__":
    main()
