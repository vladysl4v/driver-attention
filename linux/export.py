import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"

parser = argparse.ArgumentParser(description="Export a YOLO .pt model for Sony IMX500.")
parser.add_argument("--model", default="../model/best.pt", help="Path to .pt model (default: ../model/best.pt)")
parser.add_argument("--data", default="../data/dataset.yaml", help="Path to dataset YAML for calibration (default: ../data/dataset.yaml)")
args = parser.parse_args()

model = YOLO(args.model)
export_dir = Path(model.export(format="imx", data=args.data))

MODEL_DIR.mkdir(exist_ok=True)
shutil.copy2(export_dir / "packerOut.zip", MODEL_DIR / "packerOut.zip")
shutil.copy2(export_dir / "labels.txt", MODEL_DIR / "labels.txt")
print(f"Done! Copied packerOut.zip and labels.txt to {MODEL_DIR}")
