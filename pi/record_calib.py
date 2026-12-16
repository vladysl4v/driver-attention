import time
from pathlib import Path
from picamera2 import Picamera2

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "images" / "calib"
COUNT = 300
INTERVAL = 0.3  # seconds between frames (~90s total)

OUT_DIR.mkdir(parents=True, exist_ok=True)

picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"size": (640, 480)})
picam2.start(config, show_preview=True)
time.sleep(1)  # let auto-exposure & white balance settle

try:
    for i in range(COUNT):
        path = OUT_DIR / f"calib_{i:03d}.jpg"
        picam2.capture_file(str(path))
        print(f"Saved {i + 1}/{COUNT}: {path.name}")
        time.sleep(INTERVAL)
except KeyboardInterrupt:
    pass
finally:
    picam2.stop()
    print("Done!")
