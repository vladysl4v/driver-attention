import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

parser = argparse.ArgumentParser(description="Export a YOLO .pt model for Sony IMX500.")
parser.add_argument("--model", default="yolov8n.pt", help="Path to .pt model (default: pretrained yolov8n.pt)")
parser.add_argument("--data", default="coco8.yaml", help="Path to dataset YAML for calibration (default: coco8.yaml)")
args = parser.parse_args()

model = YOLO(args.model)
export_dir = Path(model.export(format="imx", data=args.data))

DATA_DIR.mkdir(exist_ok=True)
shutil.copy2(export_dir / "packerOut.zip", DATA_DIR / "packerOut.zip")
shutil.copy2(export_dir / "labels.txt", DATA_DIR / "labels.txt")
print(f"Done! Copied packerOut.zip and labels.txt to {DATA_DIR}")
