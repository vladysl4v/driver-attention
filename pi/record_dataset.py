import argparse
import time
from datetime import datetime
from pathlib import Path
from picamera2 import Picamera2

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "images" / "raw"

PHASES = [
    ("normal", "Look straight ahead + natural mirror checks (NO phone)"),
    ("head_pose", "Turn head left/right, look down/up, tilt head (NO phone)"),
    ("phone_hand", "Hold phone in hand (texting/scrolling, vary height & angle)"),
    ("phone_ear", "Hold phone to left & right ear (vary head angle)"),
    ("phone_low", "Phone low/on lap/near wheel, partially occluded"),
    ("hard_neg", "Hard negatives: hand near face/chin, cup, glasses (NO phone)"),
]

parser = argparse.ArgumentParser(description="Capture 600 diverse driver-attention images in one guided session.")
parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory")
parser.add_argument("--count", type=int, default=600, help="Total images to capture (default: 600)")
parser.add_argument("--interval", type=float, default=0.5, help="Seconds between captures (default: 0.5)")
parser.add_argument("--phase-pause", type=float, default=3.0, help="Pause in seconds between phases (default: 3.0)")
parser.add_argument("--no-preview", action="store_true", help="Disable camera preview window (for headless SSH)")
args = parser.parse_args()

session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
out_dir = args.out / session_id
out_dir.mkdir(parents=True, exist_ok=True)

per_phase = args.count // len(PHASES)
remainder = args.count % len(PHASES)

picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"size": (640, 480)})
picam2.start(config, show_preview=not args.no_preview)
time.sleep(1.5)  # let auto-exposure & white balance settle

saved = 0
try:
    for idx, (tag, instruction) in enumerate(PHASES):
        n = per_phase + (1 if idx < remainder else 0)
        print(f"\n=== Phase {idx + 1}/{len(PHASES)} [{tag}] ({n} frames) ===")
        print(f">>> {instruction}")
        if args.phase_pause > 0:
            for sec in range(int(args.phase_pause), 0, -1):
                print(f"Starting in {sec}...", flush=True)
                time.sleep(1)

        for _ in range(n):
            t0 = time.monotonic()
            path = out_dir / f"{saved:04d}_{tag}.jpg"
            picam2.capture_file(str(path))
            saved += 1
            if saved % 10 == 0 or saved == args.count:
                print(f"Saved {saved}/{args.count}: {path.name}", flush=True)
            sleep_left = args.interval - (time.monotonic() - t0)
            if sleep_left > 0:
                time.sleep(sleep_left)
except KeyboardInterrupt:
    print("\nInterrupted by user.")
finally:
    picam2.stop()
    print(f"Done! Saved {saved} images to {out_dir}")
