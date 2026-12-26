import math
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import urllib.request
import wave
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from picamera2 import MappedArray, Picamera2
from picamera2.devices import IMX500

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL = MODEL_DIR / "network.rpk"
LABELS = (MODEL_DIR / "labels.txt").read_text().splitlines()
MP_MODEL = Path.home() / ".cache" / "mediapipe" / "face_landmarker.task"
MP_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

# Detection & pose thresholds
THRESHOLD = 0.5                     # YOLO confidence threshold (tune from PR curve)
FACE_PAD = 0.30                     # 30% padding around face box for MediaPipe
BLINK_THRESH = 0.5                  # eyes closed threshold
PITCH_MIN, PITCH_MAX = -20.0, 20.0  # allowed pitch range (deg)
YAW_MIN, YAW_MAX = -25.0, 25.0      # allowed yaw range (deg)
ROLL_MIN, ROLL_MAX = -20.0, 20.0    # allowed roll range (deg)

# Label groups (supports both custom labels and COCO defaults)
FACE_LABELS = {"driver_face"}
PHONE_LABELS = {"phone", "cell phone"}
FOOD_LABELS = {"food_drink", "food", "drink", "bottle", "cup"}

FPS = 30


class SoundAlert:
    """Non-blocking beep & continuous alarm using standard Linux aplay."""

    def __init__(self):
        self._aplay = shutil.which("aplay")
        self._tmp = tempfile.TemporaryDirectory()
        self._beep_wav = Path(self._tmp.name) / "beep.wav"
        self._alarm_wav = Path(self._tmp.name) / "alarm.wav"
        self._write_tone(self._beep_wav, freq=880, duration=0.15)
        self._write_tone(self._alarm_wav, freq=1200, duration=0.25)

        self._last_beep = 0.0
        self._alarm_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._alarm_loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _write_tone(path: Path, freq: float, duration: float, sample_rate: int = 22050):
        n_samples = int(sample_rate * duration)
        frames = bytearray()
        for i in range(n_samples):
            val = int(16000 * math.sin(2.0 * math.pi * freq * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(frames)

    def _play(self, wav_path: Path, wait: bool = False):
        if not self._aplay:
            return
        try:
            proc = subprocess.Popen(
                [self._aplay, "-q", str(wav_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if wait:
                proc.wait()
        except OSError:
            pass

    def play_beep(self, cooldown: float = 5.0):
        now = time.monotonic()
        if now - self._last_beep >= cooldown:
            self._last_beep = now
            self._play(self._beep_wav, wait=False)

    def set_alarm(self, active: bool):
        if active:
            self._alarm_event.set()
        else:
            self._alarm_event.clear()

    def _alarm_loop(self):
        while not self._stop_event.is_set():
            if self._alarm_event.is_set():
                self._play(self._alarm_wav, wait=True)
                time.sleep(0.15)
            else:
                time.sleep(0.05)

    def close(self):
        self._alarm_event.clear()
        self._stop_event.set()
        self._tmp.cleanup()


class DriverStateMachine:
    """Sliding-window state machine with hysteresis and minimum alarm hold."""

    def __init__(self, fps: int = FPS, window_sec: float = 1.5, min_alarm_hold: float = 2.0):
        win = max(1, int(window_sec * fps))
        self.eyes_win = deque(maxlen=win)
        self.head_win = deque(maxlen=win)
        self.phone_win = deque(maxlen=win)
        self.food_win = deque(maxlen=win)

        self.state = "ATTENTIVE"  # ATTENTIVE | WARNING | ALARM
        self.reason = ""
        self.alarm_started_at = 0.0
        self.min_alarm_hold = min_alarm_hold

    @staticmethod
    def _ratio(buf: deque) -> float:
        return sum(buf) / len(buf) if buf else 0.0

    def update(self, eyes_closed: bool, head_droop: bool, phone: bool, food: bool) -> str:
        self.eyes_win.append(int(eyes_closed))
        self.head_win.append(int(head_droop))
        self.phone_win.append(int(phone))
        self.food_win.append(int(food))

        r_eyes = self._ratio(self.eyes_win)
        r_head = self._ratio(self.head_win)
        r_phone = self._ratio(self.phone_win)
        r_food = self._ratio(self.food_win)

        high_risk = max(r_eyes, r_head, r_phone)
        mild_risk = r_food
        now = time.monotonic()

        if self.state == "ALARM":
            held_long_enough = (now - self.alarm_started_at) >= self.min_alarm_hold
            if held_long_enough and high_risk <= 0.20:
                self.state = "WARNING" if mild_risk >= 0.70 else "ATTENTIVE"
        elif high_risk >= 0.70:
            self.state = "ALARM"
            self.alarm_started_at = now
        elif high_risk >= 0.35 or mild_risk >= 0.70:
            self.state = "WARNING"
        elif high_risk <= 0.20 and mild_risk <= 0.20:
            self.state = "ATTENTIVE"

        # Human-readable reason for HUD
        reasons = []
        if r_eyes >= 0.35:
            reasons.append("EYES CLOSED")
        if r_head >= 0.35:
            reasons.append("HEAD POSE")
        if r_phone >= 0.35:
            reasons.append("PHONE")
        if r_food >= 0.70:
            reasons.append("FOOD/DRINK")
        self.reason = " + ".join(reasons) if self.state != "ATTENTIVE" else ""

        return self.state


last_detections = []
status = {
    "state": "ATTENTIVE",
    "reason": "",
    "eyes_closed": False,
    "head_droop": False,
    "phone": False,
    "food": False,
    "pitch": 0.0,
    "yaw": 0.0,
    "roll": 0.0,
}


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

        # Bounding boxes
        for label, score, (x, y, w, h) in last_detections:
            color = (0, 255, 0) if label in FACE_LABELS else (0, 165, 255)
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(img, f"{label} {score:.2f}", (x, max(y - 6, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Top-left state badge
        state = status["state"]
        badge_colors = {
            "ATTENTIVE": (0, 180, 0),
            "WARNING": (0, 200, 255),
            "ALARM": (0, 0, 255),
        }
        badge_color = badge_colors[state]
        banner_text = f"{state}: {status['reason']}" if status["reason"] else state
        (bw, bh), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        cv2.rectangle(img, (10, 10), (bw + 28, bh + 28), badge_color, -1)
        cv2.putText(img, banner_text, (19, bh + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        # Red border when ALARM is active
        if state == "ALARM":
            cv2.rectangle(img, (0, 0), (w_img - 1, h_img - 1), (0, 0, 255), 8)

        # Top-right live metrics
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        green, red = (0, 255, 0), (0, 0, 255)

        def draw_right_segments(y_pos: int, segments: list[tuple[str, tuple[int, int, int]]]):
            total_w = sum(cv2.getTextSize(t, font, scale, 2)[0][0] for t, _ in segments)
            x_pos = w_img - total_w - 12
            for text, col in segments:
                cv2.putText(img, text, (x_pos, y_pos), font, scale, col, 2)
                x_pos += cv2.getTextSize(text, font, scale, 2)[0][0]

        p_bad = not (PITCH_MIN <= status["pitch"] <= PITCH_MAX)
        y_bad = not (YAW_MIN <= status["yaw"] <= YAW_MAX)
        r_bad = not (ROLL_MIN <= status["roll"] <= ROLL_MAX)

        rows = [
            [(f"Eyes closed: {status['eyes_closed']}", red if status["eyes_closed"] else green)],
            [
                ("Head pose: ", green),
                (f"p:{status['pitch']:+.0f} ", red if p_bad else green),
                (f"y:{status['yaw']:+.0f} ", red if y_bad else green),
                (f"r:{status['roll']:+.0f}", red if r_bad else green),
            ],
            [(f"Phone: {status['phone']}", red if status["phone"] else green)],
            [(f"Food/Drink: {status['food']}", red if status["food"] else green)],
        ]
        for i, segs in enumerate(rows):
            draw_right_segments(28 + i * 24, segs)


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

sm = DriverStateMachine(fps=FPS)
sound = SoundAlert()

imx500 = IMX500(str(MODEL))
picam2 = Picamera2(imx500.camera_num)
config = picam2.create_preview_configuration(controls={"FrameRate": FPS}, buffer_count=12)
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
        phone_seen = False
        food_seen = False

        for box, score, cls in zip(boxes, scores, classes):
            if score > THRESHOLD:
                coords = tuple(map(int, imx500.convert_inference_coords(box, metadata, picam2)))
                label = LABELS[int(cls)]
                dets.append((label, float(score), coords))
                if label in FACE_LABELS and (best_face is None or score > best_face[0]):
                    best_face = (float(score), coords)
                elif label in PHONE_LABELS:
                    phone_seen = True
                elif label in FOOD_LABELS:
                    food_seen = True

        last_detections = dets
        eyes_closed = False
        head_droop = False

        if best_face is not None:
            _, (x, y, w, h) = best_face
            fh, fw = frame.shape[:2]
            px, py = int(w * FACE_PAD), int(h * FACE_PAD)
            x1, y1 = max(0, x - px), max(0, y - py)
            x2, y2 = min(fw, x + w + px), min(fh, y + h + py)
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                res = landmarker.detect(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_RGBA2RGB))
                )
                if res.face_landmarks:
                    bs = {b.category_name: b.score for b in res.face_blendshapes[0]}
                    pitch, yaw, roll = matrix_to_euler_deg(np.array(res.facial_transformation_matrixes[0]))
                    eyes_closed = bs["eyeBlinkLeft"] > BLINK_THRESH and bs["eyeBlinkRight"] > BLINK_THRESH
                    head_droop = not (
                        PITCH_MIN <= pitch <= PITCH_MAX
                        and YAW_MIN <= yaw <= YAW_MAX
                        and ROLL_MIN <= roll <= ROLL_MAX
                    )
                    status["pitch"], status["yaw"], status["roll"] = pitch, yaw, roll

        prev_state = sm.state
        state = sm.update(eyes_closed, head_droop, phone_seen, food_seen)

        if state == "WARNING" and prev_state == "ATTENTIVE":
            sound.play_beep()
            sound.set_alarm(False)
        elif state == "ALARM":
            sound.set_alarm(True)
        else:
            sound.set_alarm(False)

        status["state"] = state
        status["reason"] = sm.reason
        status["eyes_closed"] = eyes_closed
        status["head_droop"] = head_droop
        status["phone"] = phone_seen
        status["food"] = food_seen
except KeyboardInterrupt:
    pass
finally:
    sound.close()
    landmarker.close()
    picam2.stop()
