import argparse
import urllib.request
from pathlib import Path
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_PATH = Path.home() / ".cache" / "mediapipe" / "face_landmarker.task"
KEYS = ["eyeBlinkLeft", "eyeBlinkRight", "jawOpen", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookDownLeft", "eyeLookDownRight"]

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
    num_faces=1,
)
landmarker = vision.FaceLandmarker.create_from_options(options)
result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

if not result.face_landmarks:
    print("No face detected (try --pad 0.5).")
    raise SystemExit(1)

scores = {b.category_name: b.score for b in result.face_blendshapes[0]}
for k in KEYS:
    print(f"{k:<18s} {scores[k]:.3f}", flush=True)

for i, lm in enumerate(result.face_landmarks[0]):
    color = (255, 255, 0) if i >= 468 else (0, 255, 0)
    cv2.circle(bgr, (int(lm.x * w), int(lm.y * h)), 1, color, -1)

out_path = img_path.with_name(f"{img_path.stem}_landmarks.jpg")
cv2.imwrite(str(out_path), bgr)
print(f"Saved: {out_path}", flush=True)
landmarker.close()
