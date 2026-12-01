# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "mediapipe",
#     "opencv-python-headless",
#     "numpy",
# ]
# ///

import argparse
import math
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path.home() / ".cache" / "mediapipe" / "face_landmarker.task"

DRIVER_SHAPES = [
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "jawOpen",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
]


def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading face_landmarker.task to {MODEL_PATH}...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def matrix_to_euler_deg(mat: np.ndarray) -> tuple[float, float, float]:
    """Return (pitch, yaw, roll) in degrees from MediaPipe's 4x4 transformation matrix."""
    r = mat[:3, :3]
    sy = math.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
        yaw = math.degrees(math.atan2(-r[2, 0], sy))
        roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    else:
        pitch = math.degrees(math.atan2(-r[1, 2], r[1, 1]))
        yaw = math.degrees(math.atan2(-r[2, 0], sy))
        roll = 0.0
    return pitch, yaw, roll


parser = argparse.ArgumentParser(description="Inspect MediaPipe FaceLandmarker output on a face image/crop.")
parser.add_argument("image", help="Path to face image or crop")
parser.add_argument("--out", help="Output annotated image path (default: <image>_landmarks.jpg)")
parser.add_argument("--pad", type=float, default=0.25, help="Padding fraction around tight crops (default: 0.25)")
args = parser.parse_args()

img_path = Path(args.image)
bgr = cv2.imread(str(img_path))
if bgr is None:
    raise FileNotFoundError(f"Could not read image: {img_path}")

h, w = bgr.shape[:2]
py, px = int(h * args.pad), int(w * args.pad)
if py or px:
    bgr = cv2.copyMakeBorder(bgr, py, py, px, px, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    h, w = bgr.shape[:2]

options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model())),
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    num_faces=1,
)
with vision.FaceLandmarker.create_from_options(options) as landmarker:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

if not result.face_landmarks:
    print("No face detected. Try increasing --pad (e.g. --pad 0.5) if the crop is very tight.")
    raise SystemExit(1)

landmarks = result.face_landmarks[0]
blendshapes = {b.category_name: b.score for b in result.face_blendshapes[0]}
pitch, yaw, roll = matrix_to_euler_deg(np.array(result.facial_transformation_matrixes[0]))

print(f"\nDetected {len(landmarks)} landmarks")
print(f"Head pose (deg): yaw={yaw:+.1f}  pitch={pitch:+.1f}  roll={roll:+.1f}")

print("\nDriver-attention blendshapes:")
for name in DRIVER_SHAPES:
    if name in blendshapes:
        print(f"  {name:<20s} {blendshapes[name]:.3f}")

print("\nTop 5 active blendshapes:")
for name, score in sorted(blendshapes.items(), key=lambda x: x[1], reverse=True)[:5]:
    print(f"  {name:<20s} {score:.3f}")

annotated = bgr.copy()
for i, lm in enumerate(landmarks):
    color = (255, 255, 0) if i >= 468 else (0, 255, 0)  # cyan for iris, green for face mesh
    cv2.circle(annotated, (int(lm.x * w), int(lm.y * h)), 1, color, -1)

summary = f"yaw:{yaw:+.0f} pitch:{pitch:+.0f} blink:{blendshapes['eyeBlinkLeft']:.2f}/{blendshapes['eyeBlinkRight']:.2f} jaw:{blendshapes['jawOpen']:.2f}"
cv2.putText(annotated, summary, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

out_path = Path(args.out) if args.out else img_path.with_name(f"{img_path.stem}_landmarks.jpg")
cv2.imwrite(str(out_path), annotated)
print(f"\nSaved annotated image to {out_path}")
