import argparse
import time
from datetime import datetime
from pathlib import Path
from picamera2 import Picamera2

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "images" / "raw"

parser = argparse.ArgumentParser(description="Capture dataset images at a fixed interval.")
parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory")
parser.add_argument("--count", type=int, default=600, help="Number of images (default: 600)")
parser.add_argument("--interval", type=float, default=0.5, help="Seconds between frames (default: 0.5)")
parser.add_argument("--no-preview", action="store_true", help="Disable preview window (headless SSH)")
args = parser.parse_args()

out_dir = args.out / datetime.now().strftime("%Y%m%d_%H%M%S")
out_dir.mkdir(parents=True, exist_ok=True)

picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"size": (640, 480)})
picam2.start(config, show_preview=not args.no_preview)
time.sleep(1)

saved = 0
try:
    for i in range(args.count):
        t0 = time.monotonic()
        path = out_dir / f"img_{i:04d}.jpg"
        picam2.capture_file(str(path))
        saved += 1
        print(f"Saved {saved}/{args.count}: {path.name}", flush=True)
        sleep_left = args.interval - (time.monotonic() - t0)
        if sleep_left > 0:
            time.sleep(sleep_left)
except KeyboardInterrupt:
    pass
finally:
    picam2.stop()
    print(f"Done! Saved {saved} images to {out_dir}")
