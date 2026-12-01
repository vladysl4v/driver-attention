import argparse
import math
import urllib.request
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_PATH = Path.home() / ".cache" / "mediapipe" / "face_landmarker.task"


def matrix_to_euler_deg(mat: np.ndarray) -> tuple[float, float, float]:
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

parser = argparse.ArgumentParser(description="Run MediaPipe FaceLandmarker on a face image.")
parser.add_argument("image", help="Path to face image or crop")
parser.add_argument("--pad", type=float, default=0.25, help="Border padding ratio for tight crops (default: 0.25)")
args = parser.parse_args()

if not MODEL_PATH.exists():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

img_path = Path(args.image)
bgr = cv2.imread(str(img_path))
if bgr is None:
    raise FileNotFoundError(f"Could not read: {img_path}")

h, w = bgr.shape[:2]
py, px = int(h * args.pad), int(w * args.pad)
bgr = cv2.copyMakeBorder(bgr, py, py, px, px, cv2.BORDER_CONSTANT, value=(0, 0, 0))
h, w = bgr.shape[:2]

options = vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    num_faces=1,
)
landmarker = vision.FaceLandmarker.create_from_options(options)
result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

if not result.face_landmarks:
    print("No face detected (try --pad 0.5).")
    raise SystemExit(1)

mat = np.array(result.facial_transformation_matrixes[0])
pitch, yaw, roll = matrix_to_euler_deg(mat)
print(f"Head pose (deg): yaw={yaw:+.1f}  pitch={pitch:+.1f}  roll={roll:+.1f}", flush=True)
print("Facial transformation matrix (4x4):", flush=True)
print(np.array2string(mat, precision=4, suppress_small=True), flush=True)

print("\nBlendshapes (all 52):", flush=True)
for b in sorted(result.face_blendshapes[0], key=lambda x: x.score, reverse=True):
    print(f"  {b.category_name:<24s} {b.score:.3f}", flush=True)

for i, lm in enumerate(result.face_landmarks[0]):
    color = (255, 255, 0) if i >= 468 else (0, 255, 0)
    cv2.circle(bgr, (int(lm.x * w), int(lm.y * h)), 1, color, -1)

out_path = img_path.with_name(f"{img_path.stem}_landmarks.jpg")
cv2.imwrite(str(out_path), bgr)
print(f"Saved: {out_path}", flush=True)
landmarker.close()
