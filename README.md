# driver-attention

Minimal pull-only workflow for exporting YOLO models to Sony IMX500 on a Linux PC and running inference on a Raspberry Pi.

- **Linux PC (`linux/`)**: Exports a `.pt` model to `data/packerOut.zip` and `data/labels.txt` (tracked in git).
- **Raspberry Pi (`pi/`)**: Pulls the repo, packages `data/packerOut.zip` into `data/network.rpk` locally, and runs `pi/main.py`.

## Linux (Export)

Requires [`uv`](https://docs.astral.sh/uv/) and Java (required by the IMX500 converter).

```bash
cd linux
uv sync
```

Export the default pretrained `yolov8n.pt` (calibrated with `coco8.yaml`):

```bash
uv run export.py
```

Export a custom `.pt` model and dataset YAML:

```bash
uv run export.py --model ../data/model.pt --data /path/to/dataset.yaml
```

Then commit and push `data/packerOut.zip` and `data/labels.txt`:

```bash
git add data/packerOut.zip data/labels.txt
git commit -m "Update IMX500 model export"
git push
```

## Raspberry Pi (Run)

Install the IMX500 and Picamera2 packages once:

```bash
sudo apt update
sudo apt install -y imx500-all imx500-tools python3-picamera2
```

Pull the latest export, package `network.rpk` locally, and run inference:

```bash
git pull
imx500-package -i data/packerOut.zip -o data/
python3 pi/main.py
```
