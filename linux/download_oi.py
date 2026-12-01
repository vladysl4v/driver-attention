# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "fiftyone",
#     "pyyaml",
# ]
# ///

import argparse
from pathlib import Path
import fiftyone as fo
import fiftyone.zoo as foz
import yaml

CLASSES = ["Human face", "Mobile phone"]
SPLITS = [("train", "train"), ("validation", "val")]

parser = argparse.ArgumentParser(description="Download a balanced Open Images V7 subset in YOLO format.")
parser.add_argument("--out", default="../datasets/oi_yolo", help="Output directory (default: ../datasets/oi_yolo)")
parser.add_argument("--train-per-class", type=int, default=800, help="Max train images per class (default: 800)")
parser.add_argument("--val-per-class", type=int, default=150, help="Max val images per class (default: 150)")
args = parser.parse_args()

out_dir = Path(args.out).resolve()
per_class = {"train": args.train_per_class, "validation": args.val_per_class}

for oi_split, yolo_split in SPLITS:
    merged = fo.Dataset()
    temp_names = []
    for cls in CLASSES:
        name = f"oi_{oi_split}_{cls.lower().replace(' ', '_')}"
        if fo.dataset_exists(name):
            fo.delete_dataset(name)
        ds = foz.load_zoo_dataset(
            "open-images-v7",
            split=oi_split,
            label_types=["detections"],
            classes=[cls],
            max_samples=per_class[oi_split],
            only_matching=False,
            shuffle=True,
            dataset_name=name,
        )
        merged.merge_samples(ds)
        temp_names.append(name)

    merged.export(
        export_dir=str(out_dir),
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="ground_truth",
        split=yolo_split,
        classes=CLASSES,
    )
    fo.delete_dataset(merged.name)
    for name in temp_names:
        fo.delete_dataset(name)

yaml_path = out_dir / "dataset.yaml"
cfg = yaml.safe_load(yaml_path.read_text())
cfg["names"] = {0: "driver_face", 1: "phone"}
yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

print(f"Done! Exported Open Images V7 YOLO dataset to {out_dir}")
print(f"Dataset YAML: {yaml_path}")
