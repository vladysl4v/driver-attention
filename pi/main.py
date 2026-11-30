from pathlib import Path
from picamera2 import Picamera2
from picamera2.devices import IMX500

DATA = Path(__file__).resolve().parent.parent / "data"
MODEL = DATA / "network.rpk"
LABELS = (DATA / "labels.txt").read_text().splitlines()
THRESHOLD = 0.5

imx500 = IMX500(str(MODEL))
intrinsics = imx500.network_intrinsics
intrinsics.bbox_normalization = True
intrinsics.bbox_order = "xy"
intrinsics.ignore_dash_labels = True
intrinsics.labels = LABELS

picam2 = Picamera2(imx500.camera_num)
config = picam2.create_preview_configuration(controls={"FrameRate": 30}, buffer_count=12)
picam2.start(config, show_preview=False)

try:
    while True:
        metadata = picam2.capture_metadata()
        outputs = imx500.get_outputs(metadata, add_batch=True)
        if outputs is None:
            continue
        boxes, scores, classes = outputs[0][0], outputs[1][0], outputs[2][0]
        for box, score, cls in zip(boxes, scores, classes):
            if score > THRESHOLD:
                print(f"{LABELS[int(cls)]}: {score:.2f}  box={box}")
except KeyboardInterrupt:
    pass
finally:
    picam2.stop()
