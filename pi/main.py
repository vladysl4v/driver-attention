from pathlib import Path
import cv2
from picamera2 import MappedArray, Picamera2
from picamera2.devices import IMX500

DATA = Path(__file__).resolve().parent.parent / "data"
MODEL = DATA / "network.rpk"
LABELS = (DATA / "labels.txt").read_text().splitlines()
THRESHOLD = 0.5

last_detections = []


def draw(request):
    with MappedArray(request, "main") as m:
        for label, score, (x, y, w, h) in last_detections:
            cv2.rectangle(m.array, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(m.array, f"{label} {score:.2f}", (x, max(y - 6, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


imx500 = IMX500(str(MODEL))
picam2 = Picamera2(imx500.camera_num)
config = picam2.create_preview_configuration(controls={"FrameRate": 30}, buffer_count=12)
picam2.pre_callback = draw
imx500.show_network_fw_progress_bar()
picam2.start(config, show_preview=True)

try:
    while True:
        metadata = picam2.capture_metadata()
        outputs = imx500.get_outputs(metadata, add_batch=True)
        if outputs is None:
            continue
        _, input_h = imx500.get_input_size()
        boxes, scores, classes = outputs[0][0], outputs[1][0], outputs[2][0]
        boxes = (boxes / input_h)[:, [1, 0, 3, 2]]
        dets = []
        for box, score, cls in zip(boxes, scores, classes):
            if score > THRESHOLD:
                coords = tuple(map(int, imx500.convert_inference_coords(box, metadata, picam2)))
                label = LABELS[int(cls)]
                dets.append((label, score, coords))
                print(f"{label}: {score:.2f}  box={coords}")
        last_detections = dets
except KeyboardInterrupt:
    pass
finally:
    picam2.stop()
