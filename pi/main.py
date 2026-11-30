from pathlib import Path
from picamera2 import Picamera2
from picamera2.devices import IMX500

DATA = Path(__file__).resolve().parent.parent / "data"
MODEL = DATA / "network.rpk"
LABELS = (DATA / "labels.txt").read_text().splitlines()
THRESHOLD = 0.5

imx500 = IMX500(str(MODEL))
picam2 = Picamera2(imx500.camera_num)
config = picam2.create_preview_configuration(controls={"FrameRate": 30}, buffer_count=12)
imx500.show_network_fw_progress_bar()
picam2.start(config, show_preview=False)

try:
    while True:
        metadata = picam2.capture_metadata()
        outputs = imx500.get_outputs(metadata, add_batch=True)
        if outputs is None:
            continue
        _, input_h = imx500.get_input_size()
        boxes, scores, classes = outputs[0][0], outputs[1][0], outputs[2][0]
        boxes = (boxes / input_h)[:, [1, 0, 3, 2]]
        for box, score, cls in zip(boxes, scores, classes):
            if score > THRESHOLD:
                coords = imx500.convert_inference_coords(box, metadata, picam2)
                print(f"{LABELS[int(cls)]}: {score:.2f}  box={coords}")
except KeyboardInterrupt:
    pass
finally:
    picam2.stop()
