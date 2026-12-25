# driver-attention

End-to-end workflow for labeling a custom dataset, training a YOLO model, exporting/quantizing it for the Sony IMX500 AI Camera, and running live inference on a Raspberry Pi.

## Repository Structure

```text
driver-attention/
├── data/
│   ├── train/            # Training images & labels (not tracked in git)
│   ├── val/              # Validation images & labels (not tracked in git)
│   └── dataset.yaml      # YOLO dataset config
├── model/
│   ├── packerOut.zip     # Exported IMX500 model (tracked in git)
│   ├── labels.txt        # Class labels (tracked in git)
│   └── network.rpk       # Packaged locally on the Raspberry Pi (not tracked)
├── linux/
│   ├── train.py          # Train a YOLOv8n / YOLO11n model
│   ├── export.py         # Quantize & export .pt -> model/packerOut.zip & model/labels.txt
│   └── pyproject.toml    # uv Python environment
└── pi/
    ├── record_dataset.py # Capture training images on the Pi
    └── main.py           # Live IMX500 + MediaPipe inference on the Pi
```

---

## 1. Label Your Raw Images (Any PC)

Start with a folder of raw `.jpg` images (e.g., captured on the Pi with `pi/record_dataset.py` — aim for **≥ 300 images** under demo conditions).

1. Install and launch Label Studio (requires [`uv`](https://docs.astral.sh/uv/)):
   ```bash
   uv tool install label-studio
   label-studio
   ```
2. Open `http://localhost:8080`, create a project, and import your images.
3. Go to **Settings → Labeling Interface → Object Detection with Bounding Boxes** and add your class names (note: `pi/main.py` expects `driver_face` for face cropping).
4. Label your images, then export as **YOLO with Images** and unzip into a local folder (e.g., `../datasets/raw_export/`):
   ```text
   raw_export/
   ├── images/
   ├── labels/
   ├── classes.txt
   └── notes.json
   ```

---

## 2. Split Dataset & Create `dataset.yaml` (Any PC)

Split your labeled data into train/validation sets (e.g., 80/20) and create a `dataset.yaml` file (you can use your dataset-prep script such as `prepare_training_data.py`):

```text
my_dataset/
├── train/
│   ├── images/
│   └── labels/
├── validation/
│   ├── images/
│   └── labels/
└── dataset.yaml
```

Example `dataset.yaml`:
```yaml
train: train/images
val: validation/images
names:
  0: driver_face
  1: phone
```

---

## 3. Train the YOLO Model (Windows, Linux, or Colab)

Only **YOLOv8n** (`yolov8n.pt`) and **YOLO11n** (`yolo11n.pt`) can be exported to the IMX500.

From `linux/`:
```bash
cd linux
uv sync
uv run train.py \
  --model yolov8n.pt \
  --data ../data/dataset.yaml \
  --epochs 50 \
  --batch 32 \
  --name v8n_driver_phone
```

Outputs are saved under `linux/runs/detect/<name>/`:
- `weights/best.pt` — trained float model
- `BoxPR_curve.png`, `results.png`, `confusion_matrix_normalized.png` — use `BoxPR_curve.png` to choose and justify your confidence threshold.

> If you trained on Windows or Colab, copy `best.pt` (and your calibration dataset + `dataset.yaml`) to a Linux machine for the next step.

---

## 4. Export & Quantize for IMX500 (Linux)

Requires [`uv`](https://docs.astral.sh/uv/) and **Java 17** (needed by the Sony IMX500 converter).

From `linux/`:
```bash
cd linux
uv sync
uv run export.py \
  --model runs/detect/v8n_driver_phone/weights/best.pt \
  --data ../data/dataset.yaml
```

This runs INT8 post-training quantization (using the validation images in `dataset.yaml` as calibration data) and automatically copies:
- `model/packerOut.zip`
- `model/labels.txt`

---

## 5. Validate Float vs. Quantized Model (Linux)

Compare `mAP50` and `mAP50-95` of the float model vs. the quantized INT8 model before deploying to the Pi:

```bash
cd linux

# Float model
uv run yolo val \
  model=runs/detect/v8n_driver_phone/weights/best.pt \
  data=../data/dataset.yaml

# Quantized INT8 model (simulated on CPU, ~2s per image)
uv run yolo val \
  model=runs/detect/v8n_driver_phone/weights/best_imx_model \
  data=../data/dataset.yaml
```

---

## 6. Push Export to Git

From the repository root:
```bash
git add model/packerOut.zip model/labels.txt
git commit -m "Update IMX500 model export"
git push
```

*(Alternatively, copy `model/packerOut.zip` and `model/labels.txt` to the Pi via `scp` or a USB stick.)*

---

## 7. Package & Run on the Raspberry Pi

Install the IMX500 and Picamera2 packages once:
```bash
sudo apt update
sudo apt install -y imx500-all imx500-tools python3-picamera2
```

Pull the latest export, package `network.rpk` locally, and run inference:
```bash
git pull
imx500-package -i model/packerOut.zip -o model/
python3 pi/main.py
```
