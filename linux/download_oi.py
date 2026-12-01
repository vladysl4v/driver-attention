import argparse
import csv
import random
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MIDS = {"/m/0dzct": 0, "/m/050k8": 1}  # 0: driver_face (Human face), 1: phone (Mobile phone)
CSV_URLS = {
    "train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
}
CACHE_DIR = Path.home() / ".cache" / "openimages"

parser = argparse.ArgumentParser(description="Download a balanced Open Images V7 subset in YOLO format (stdlib only).")
parser.add_argument("--out", default="../datasets/oi_yolo", help="Output directory (default: ../datasets/oi_yolo)")
parser.add_argument("--train-per-class", type=int, default=800, help="Max train images per class (default: 800)")
parser.add_argument("--val-per-class", type=int, default=150, help="Max val images per class (default: 150)")
parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
args = parser.parse_args()

rng = random.Random(args.seed)
out_dir = Path(args.out).resolve()
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def get_csv(split: str) -> Path:
    path = CACHE_DIR / f"{split}-annotations-bbox.csv"
    if not path.exists():
        print(f"Downloading {split} annotations CSV...")
        urllib.request.urlretrieve(CSV_URLS[split], path)
    return path


def download_split(oi_split: str, yolo_split: str, per_class: int) -> None:
    csv_path = get_csv(oi_split)
    boxes_by_img: dict[str, list[str]] = defaultdict(list)
    imgs_by_cls: dict[int, set[str]] = {0: set(), 1: set()}

    print(f"Scanning {csv_path.name} for Human face & Mobile phone...")
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            cls_id = MIDS.get(row["LabelName"])
            if cls_id is None:
                continue
            xmin, xmax = float(row["XMin"]), float(row["XMax"])
            ymin, ymax = float(row["YMin"]), float(row["YMax"])
            xc, yc = (xmin + xmax) / 2, (ymin + ymax) / 2
            w, h = xmax - xmin, ymax - ymin
            img_id = row["ImageID"]
            boxes_by_img[img_id].append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
            imgs_by_cls[cls_id].add(img_id)

    selected: set[str] = set()
    for cls_id in (0, 1):
        pool = sorted(imgs_by_cls[cls_id])
        selected.update(rng.sample(pool, min(per_class, len(pool))))

    img_dir = out_dir / "images" / yolo_split
    lbl_dir = out_dir / "labels" / yolo_split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    def fetch(img_id: str) -> bool:
        img_path = img_dir / f"{img_id}.jpg"
        lbl_path = lbl_dir / f"{img_id}.txt"
        if not img_path.exists():
            url = f"https://s3.amazonaws.com/open-images-dataset/{oi_split}/{img_id}.jpg"
            try:
                urllib.request.urlretrieve(url, img_path)
            except Exception:
                return False
        lbl_path.write_text("\n".join(boxes_by_img[img_id]) + "\n")
        return True

    print(f"Downloading {len(selected)} {yolo_split} images...")
    with ThreadPoolExecutor(max_workers=16) as pool:
        ok = sum(pool.map(fetch, sorted(selected)))
    print(f"Saved {ok}/{len(selected)} {yolo_split} images to {img_dir}")


download_split("train", "train", args.train_per_class)
download_split("validation", "val", args.val_per_class)

yaml_path = out_dir / "dataset.yaml"
yaml_path.write_text(
    "train: images/train\n"
    "val: images/val\n"
    "names:\n"
    "  0: driver_face\n"
    "  1: phone\n"
)
print(f"Done! Dataset YAML: {yaml_path}")
