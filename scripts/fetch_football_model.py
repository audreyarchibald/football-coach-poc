#!/usr/bin/env python3
"""Fetch a football ONNX detector, or fine-tune one on a public dataset.

The default path downloads a published YOLOv8 fine-tune and exports ONNX next
to this repo:

  python3 scripts/fetch_football_model.py
  python3 scripts/fetch_football_model.py --imgsz 800

Weights land in models/football.onnx, which is gitignored. The app prefers
that file and falls back to models/yolov8n.onnx.

Licences
--------
This application is MIT. The weights are not.

* The downloaded checkpoint is
  https://huggingface.co/uisikdag/yolo-v8-football-players-detection
  (best.pt). It is a fine-tune of Ultralytics YOLOv8. Ultralytics model
  weights are AGPL-3.0 (https://ultralytics.com/license). The Hugging Face
  card does not grant a separate, more permissive licence, so treat the
  .pt and the exported .onnx as AGPL-3.0. Shipping them inside an MIT
  build does not relicense them.
* The checkpoint's class names are ball, goalkeeper, player, referee, in
  that order, and its recorded training size is 800. The data.yaml path
  stored in the file points at Roboflow's football-players-detection
  dataset, which Roboflow publishes as CC BY 4.0. Attribute Roboflow if
  you redistribute those images:
  https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc
* ``--train`` starts from Ultralytics ``yolov8n.pt`` (also AGPL-3.0) and
  downloads that same dataset through the Roboflow API. The fine-tune is
  still AGPL-3.0. Set ROBOFLOW_API_KEY. Roboflow asks for a free key even
  for this public dataset.

Do not commit the .onnx or .pt files.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PT_URL = (
    "https://huggingface.co/uisikdag/yolo-v8-football-players-detection/resolve/main/best.pt"
)
DEFAULT_OUTPUT = ROOT / "models" / "football.onnx"
CACHE = ROOT / "scripts" / ".cache"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="ONNX path to write")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Square export size. Default: 1280 for the downloaded checkpoint, or 1280 with --train.",
    )
    parser.add_argument("--pt-url", default=DEFAULT_PT_URL, help="Checkpoint URL used when not training")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing ONNX file")
    parser.add_argument("--train", action="store_true", help="Fine-tune yolov8n on the Roboflow dataset")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--base", default="yolov8n.pt", help="Ultralytics checkpoint to fine-tune (AGPL-3.0)")
    parser.add_argument("--dataset-version", type=int, default=1)
    parser.add_argument("--dataset-dir", type=Path, default=CACHE / "football-players-detection")
    args = parser.parse_args()

    output = args.output if args.output.is_absolute() else ROOT / args.output
    if output.exists() and not args.force:
        print(f"{output} already exists. Pass --force to replace it.")
        return 0

    if args.train:
        pt_path = train(args)
        imgsz = args.imgsz or 1280
    else:
        pt_path = download_checkpoint(args.pt_url, CACHE / "football-best.pt")
        # The checkpoint was trained at 800. Exporting at 1280 keeps those weights
        # and gives the ball more pixels on a wide broadcast frame.
        imgsz = args.imgsz or 1280
    export_onnx(pt_path, output, imgsz)
    print(
        "Done. Restart the app (or leave the profile on Auto). "
        "models/football.onnx is preferred over models/yolov8n.onnx."
    )
    print("The ONNX file is AGPL-3.0. The Rust app stays MIT. Do not commit the weights.")
    return 0


def download_checkpoint(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        print(f"using cached checkpoint {dest}")
        return dest
    print(f"downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "football-coach-poc-fetch/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, dest.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    print(f"saved {dest} ({dest.stat().st_size} bytes)")
    return dest


def export_onnx(pt_path: Path, onnx_path: Path, imgsz: int | None) -> None:
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit(
            "Ultralytics is required to export ONNX.\n"
            "  python3 -m pip install ultralytics\n"
            "Ultralytics is AGPL-3.0. It is only needed for this export, not to run the app."
        )

    model = YOLO(str(pt_path))
    print("class names:", getattr(model, "names", None))
    trained = None
    overrides = getattr(model, "overrides", None)
    if isinstance(overrides, dict):
        trained = overrides.get("imgsz")
    if imgsz is None:
        imgsz = int(trained or 800)
        print(f"export imgsz={imgsz} (checkpoint imgsz={trained})")
    else:
        print(f"export imgsz={imgsz} (checkpoint imgsz={trained})")

    exported = Path(model.export(format="onnx", imgsz=int(imgsz), dynamic=False, opset=12))
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != onnx_path.resolve():
        shutil.move(exported, onnx_path)
    print(f"wrote {onnx_path}")


def train(args: argparse.Namespace) -> Path:
    import os

    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        sys.exit(
            "ROBOFLOW_API_KEY is required for --train.\n"
            "The dataset is Roboflow football-players-detection (CC BY 4.0). "
            "Roboflow's download API still requires a free key."
        )
    try:
        from roboflow import Roboflow
        from ultralytics import YOLO
    except ImportError:
        sys.exit("pip install ultralytics roboflow")

    print("Dataset: Roboflow football-players-detection-3zvbc, CC BY 4.0.")
    print("Attribute Roboflow if you redistribute the images.")
    print(f"Base checkpoint {args.base} is Ultralytics AGPL-3.0. The fine-tune stays AGPL-3.0.")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("roboflow-jvuqo").project("football-players-detection-3zvbc")
    dataset = project.version(args.dataset_version).download("yolov8", location=str(args.dataset_dir))
    data_yaml = Path(dataset.location) / "data.yaml"
    if not data_yaml.is_file():
        sys.exit(f"Roboflow download did not write {data_yaml}")

    imgsz = args.imgsz or 1280
    model = YOLO(args.base)
    run_dir = args.dataset_dir / "runs"
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=imgsz,
        project=str(run_dir),
        name="football",
        exist_ok=True,
    )
    best = run_dir / "football" / "weights" / "best.pt"
    if not best.is_file():
        sys.exit(f"training finished without {best}")
    return best


if __name__ == "__main__":
    raise SystemExit(main())
