import argparse
from pathlib import Path
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Train a YOLO model locally.")
    parser.add_argument("--model", default="yolov8n.pt", help="Base .pt model (default: yolov8n.pt)")
    parser.add_argument("--data", default="../data/dataset.yaml", help="Path to dataset YAML")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs (default: 50)")
    parser.add_argument("--batch", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (default: 640)")
    parser.add_argument("--device", default="0", help="Training device, e.g. 0 for GPU or cpu (default: 0)")
    parser.add_argument("--name", default="v8n_driver_phone", help="Run name under runs/detect/ (default: v8n_driver_phone)")
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        patience=15,
        project="runs/detect",
        name=args.name,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    print(f"Done! Best weights: {best_pt}")
    print(f"Next: uv run export.py --model {best_pt} --data {args.data}")


if __name__ == "__main__":
    main()
