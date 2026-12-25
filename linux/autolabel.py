"""Auto-label driver_face (MediaPipe) + phone & food_drink (YOLO11x) for Label Studio.

Generates:
  1. <out>/label_studio_tasks.json  (import into Label Studio with pre-drawn boxes)
  2. <out>/labels/*.txt             (YOLO format backup)
  3. <out>/classes.txt              (driver_face, phone, food_drink)

Usage:
  cd driver-attention/linux
  uv run autolabel.py --input ../../datasets/driver --out ../../datasets/driver_autolabel
"""

import argparse
import json
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from ultralytics import YOLO

MP_FACE_MODEL = Path.home() / ".cache" / "mediapipe" / "blaze_face_short_range.tflite"
MP_FACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)

# COCO class IDs -> our classes
PHONE_COCO_IDS = {67}  # cell phone
FOOD_DRINK_COCO_IDS = {
    39,  # bottle
    40,  # wine glass
    41,  # cup
    46,  # banana
    47,  # apple
    48,  # sandwich
    49,  # orange
    52,  # hot dog
    53,  # pizza
    54,  # donut
    55,  # cake
}

CLASS_NAMES = ["driver_face", "phone", "food_drink"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def ensure_mediapipe_model() -> Path:
    if not MP_FACE_MODEL.exists():
        MP_FACE_MODEL.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe FaceDetector to {MP_FACE_MODEL}...")
        urllib.request.urlretrieve(MP_FACE_URL, MP_FACE_MODEL)
    return MP_FACE_MODEL


def clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def main():
    parser = argparse.ArgumentParser(description="Auto-label driver_face, phone, and food_drink.")
    parser.add_argument("--input", type=Path, default=Path("../../datasets/driver"), help="Root folder of images")
    parser.add_argument("--out", type=Path, default=Path("../../datasets/driver_autolabel"), help="Output folder")
    parser.add_argument("--yolo-model", default="yolo11x.pt", help="Pretrained COCO YOLO model (default: yolo11x.pt)")
    parser.add_argument("--conf", type=float, default=0.30, help="YOLO confidence threshold (default: 0.30)")
    parser.add_argument("--face-conf", type=float, default=0.40, help="MediaPipe face threshold (default: 0.40)")
    parser.add_argument("--device", default="", help="YOLO device, e.g. 0 or cpu (default: auto)")
    args = parser.parse_args()

    in_root = args.input.resolve()
    out_dir = args.out.resolve()
    lbl_dir = out_dir / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in in_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"No images found under {in_root}")
    print(f"Found {len(images)} images under {in_root}")

    face_model_path = ensure_mediapipe_model()
    detector = vision.FaceDetector.create_from_options(
        vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(face_model_path)),
            min_detection_confidence=args.face_conf,
        )
    )
    yolo = YOLO(args.yolo_model)

    tasks = []
    counts = {name: 0 for name in CLASS_NAMES}

    for idx, img_path in enumerate(images, 1):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h_img, w_img = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        ls_results = []
        yolo_lines = []

        # 1. MediaPipe -> driver_face (keep highest-confidence face)
        mp_res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb))
        if mp_res.detections:
            best = max(mp_res.detections, key=lambda d: d.categories[0].score)
            bb = best.bounding_box
            score = float(best.categories[0].score)
            x_pct = clamp(bb.origin_x / w_img * 100.0)
            y_pct = clamp(bb.origin_y / h_img * 100.0)
            w_pct = clamp(bb.width / w_img * 100.0, 0.0, 100.0 - x_pct)
            h_pct = clamp(bb.height / h_img * 100.0, 0.0, 100.0 - y_pct)

            ls_results.append({
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "original_width": w_img,
                "original_height": h_img,
                "score": round(score, 4),
                "value": {
                    "x": round(x_pct, 3),
                    "y": round(y_pct, 3),
                    "width": round(w_pct, 3),
                    "height": round(h_pct, 3),
                    "rotation": 0,
                    "rectanglelabels": ["driver_face"],
                },
            })
            xc = (x_pct + w_pct / 2.0) / 100.0
            yc = (y_pct + h_pct / 2.0) / 100.0
            yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {w_pct/100.0:.6f} {h_pct/100.0:.6f}")
            counts["driver_face"] += 1

        # 2. YOLO11x -> phone & food_drink
        preds = yolo.predict(img_bgr, conf=args.conf, device=args.device or None, verbose=False)[0]
        for box in preds.boxes:
            cls_id = int(box.cls[0])
            if cls_id in PHONE_COCO_IDS:
                our_id, our_name = 1, "phone"
            elif cls_id in FOOD_DRINK_COCO_IDS:
                our_id, our_name = 2, "food_drink"
            else:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            score = float(box.conf[0])
            x_pct = clamp(x1 / w_img * 100.0)
            y_pct = clamp(y1 / h_img * 100.0)
            w_pct = clamp((x2 - x1) / w_img * 100.0, 0.0, 100.0 - x_pct)
            h_pct = clamp((y2 - y1) / h_img * 100.0, 0.0, 100.0 - y_pct)

            ls_results.append({
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "original_width": w_img,
                "original_height": h_img,
                "score": round(score, 4),
                "value": {
                    "x": round(x_pct, 3),
                    "y": round(y_pct, 3),
                    "width": round(w_pct, 3),
                    "height": round(h_pct, 3),
                    "rotation": 0,
                    "rectanglelabels": [our_name],
                },
            })
            xc = (x_pct + w_pct / 2.0) / 100.0
            yc = (y_pct + h_pct / 2.0) / 100.0
            yolo_lines.append(f"{our_id} {xc:.6f} {yc:.6f} {w_pct/100.0:.6f} {h_pct/100.0:.6f}")
            counts[our_name] += 1

        rel_path = img_path.relative_to(in_root).as_posix()
        ls_rel_path = img_path.relative_to(in_root.parent).as_posix()
        tasks.append({
            "data": {"image": f"/data/local-files/?d={ls_rel_path}"},
            "predictions": [{"model_version": "mediapipe+yolo11x", "result": ls_results}],
        })

        # Save YOLO .txt backup (preserving subfolder prefix to avoid name collisions)
        safe_stem = rel_path.replace("/", "__").rsplit(".", 1)[0]
        (lbl_dir / f"{safe_stem}.txt").write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))

        if idx % 100 == 0 or idx == len(images):
            print(f"Processed {idx}/{len(images)} | boxes: {counts}")

    detector.close()

    (out_dir / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n")
    ls_json = out_dir / "label_studio_tasks.json"
    ls_json.write_text(json.dumps(tasks, indent=2))

    print(f"\nDone! Saved Label Studio tasks to: {ls_json}")
    print(f"Total boxes: {counts}")
    print("\n--- How to import into Label Studio ---")
    print("1. Start Label Studio with local file serving enabled:")
    print(f"   LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT={in_root.parent} uv run label-studio")
    print("2. In your project: Settings -> Labeling Interface -> Code, paste:")
    print('   <View><Image name="image" value="$image"/><RectangleLabels name="label" toName="image">')
    print('     <Label value="driver_face" background="#00ff00"/>')
    print('     <Label value="phone" background="#ff8800"/>')
    print('     <Label value="food_drink" background="#00aaff"/>')
    print("   </RectangleLabels></View>")
    print(f"3. Click Import -> upload {ls_json}")


if __name__ == "__main__":
    main()
