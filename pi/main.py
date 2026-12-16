import math
import urllib.request
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from picamera2 import MappedArray, Picamera2
from picamera2.devices import IMX500

DATA = Path(__file__).resolve().parent.parent / "data"
MODEL = DATA / "network.rpk"
LABELS = (DATA / "labels.txt").read_text().splitlines()
MP_MODEL = Path.home() / ".cache" / "mediapipe" / "face_landmarker.task"
MP_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

THRESHOLD = 0.5
FACE_PAD = 0.30     # 30% padding around face box for MediaPipe
BLINK_THRESH = 0.5  # eyes closed threshold
PITCH_MIN, PITCH_MAX = -20.0, 20.0  # allowed pitch range (deg)
ROLL_MIN, ROLL_MAX = -20.0, 20.0    # allowed roll range (deg)

last_detections = []
status = {"eyes_closed": False, "head_droop": False, "pitch": 0.0, "roll": 0.0}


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


def draw(request):
    with MappedArray(request, "main") as m:
        img = m.array
        h_img, w_img = img.shape[:2]

        for label, score, (x, y, w, h) in last_detections:
            color = (0, 255, 0) if label == "driver_face" else (0, 165, 255)
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(img, f"{label} {score:.2f}", (x, max(y - 6, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        lines = [
            (f"Eyes closed: {status['eyes_closed']}", status["eyes_closed"]),
            (f"Head droop: {status['head_droop']} (p:{status['pitch']:+.0f} r:{status['roll']:+.0f})", status["head_droop"]),
        ]
        for i, (text, alert) in enumerate(lines):
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            color = (0, 0, 255) if alert else (0, 255, 0)
            cv2.putText(img, text, (w_img - tw - 12, 28 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


if not MP_MODEL.exists():
    MP_MODEL.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MP_URL, MP_MODEL)

landmarker = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MP_MODEL)),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )
)

imx500 = IMX500(str(MODEL))
picam2 = Picamera2(imx500.camera_num)
config = picam2.create_preview_configuration(controls={"FrameRate": 30}, buffer_count=12)
picam2.pre_callback = draw
imx500.show_network_fw_progress_bar()
picam2.start(config, show_preview=True)

try:
    while True:
        req = picam2.capture_request()
        metadata = req.get_metadata()
        frame = req.make_array("main")
        req.release()

        outputs = imx500.get_outputs(metadata, add_batch=True)
        if outputs is None:
            continue

        _, input_h = imx500.get_input_size()
        boxes, scores, classes = outputs[0][0], outputs[1][0], outputs[2][0]
        boxes = (boxes / input_h)[:, [1, 0, 3, 2]]

        dets = []
        best_face = None
        for box, score, cls in zip(boxes, scores, classes):
            if score > THRESHOLD:
                coords = tuple(map(int, imx500.convert_inference_coords(box, metadata, picam2)))
                label = LABELS[int(cls)]
                dets.append((label, float(score), coords))
                if label == "driver_face" and (best_face is None or score > best_face[0]):
                    best_face = (float(score), coords)
        last_detections = dets

        if best_face is None:
            continue

        _, (x, y, w, h) = best_face
        fh, fw = frame.shape[:2]
        px, py = int(w * FACE_PAD), int(h * FACE_PAD)
        x1, y1 = max(0, x - px), max(0, y - py)
        x2, y2 = min(fw, x + w + px), min(fh, y + h + py)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_RGBA2RGB)))
        if not res.face_landmarks:
            continue

        bs = {b.category_name: b.score for b in res.face_blendshapes[0]}
        pitch, _, roll = matrix_to_euler_deg(np.array(res.facial_transformation_matrixes[0]))

        status["eyes_closed"] = bs["eyeBlinkLeft"] > BLINK_THRESH and bs["eyeBlinkRight"] > BLINK_THRESH
        status["head_droop"] = not (PITCH_MIN <= pitch <= PITCH_MAX and ROLL_MIN <= roll <= ROLL_MAX)
        status["pitch"] = pitch
        status["roll"] = roll
except KeyboardInterrupt:
    pass
finally:
    landmarker.close()
    picam2.stop()
