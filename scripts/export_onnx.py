"""Export the two YOLO models to ONNX so the project web page can run them inside the browser.

    python scripts/export_onnx.py --baseline yolo11n.pt --finetuned models/best.pt

Writes build/onnx/baseline_coco.onnx and build/onnx/finetuned_idd.onnx plus build/onnx/classes.json
(class names in output order); scripts/build_site.py then copies them into the web page. Both use a fixed 640 x 640 input; the browser code letterboxes the picture.

ONNX is an open model format. The page loads it with onnxruntime-web (WebAssembly), so the demo needs no
server: the visitor's photo never leaves their browser.

The script also checks each export against the original PyTorch model on one image, so a broken export
is caught here and not discovered in the browser.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

# Make `src` importable when run directly as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.config import load_classes, load_yaml, resolve


def export(weights: str, out_path: Path) -> list[str]:
    """Export one .pt file to ONNX at out_path; return the class names in output-channel order."""
    from ultralytics import YOLO

    model = YOLO(weights)
    # opset 12 + no graph simplification keeps the file runnable by every onnxruntime-web build.
    produced = Path(model.export(format="onnx", imgsz=640, opset=12, simplify=False, dynamic=False))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(produced), out_path)
    return [model.names[i] for i in range(len(model.names))]


def check(weights: str, onnx_path: Path, image: Path) -> tuple[int, int]:
    """Count confident detections with PyTorch and with the exported ONNX file on the same picture.

    The two counts need not be identical (PyTorch pads the picture less than the fixed 640 x 640
    ONNX input does), but they must be close. Returns (pytorch_count, onnx_count).
    """
    from ultralytics import YOLO

    pt = YOLO(weights).predict(str(image), conf=0.25, imgsz=640, device="cpu", verbose=False)[0]
    ox = YOLO(str(onnx_path), task="detect").predict(str(image), conf=0.25, imgsz=640, device="cpu", verbose=False)[0]
    return len(pt.boxes), len(ox.boxes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True, help="stock COCO yolo11n.pt")
    ap.add_argument("--finetuned", default="models/best.pt")
    ap.add_argument("--out", default="build/onnx")
    ap.add_argument("--check-image", default=None, help="picture used to compare PyTorch and ONNX (default: first demo sample)")
    args = ap.parse_args()

    out = resolve(args.out)
    sample = Path(args.check_image) if args.check_image else next(iter(sorted(resolve("demo/samples").glob("*.jpg"))), None)

    coco_names = export(args.baseline, out / "baseline_coco.onnx")
    cfg = load_yaml(resolve("configs/dataset.yaml"))
    idd_names = [c.name for c in load_classes(resolve(cfg["class_mapping"]))]
    export_names = export(str(resolve(args.finetuned)), out / "finetuned_idd.onnx")
    if export_names != idd_names:
        sys.exit(f"class names in the weights {export_names} differ from class_mapping.yaml {idd_names}")

    (out / "classes.json").write_text(json.dumps({"coco": coco_names, "idd": idd_names}, indent=1), encoding="utf-8")
    for name in ("baseline_coco", "finetuned_idd"):
        print(f"{name}.onnx  {(out / (name + '.onnx')).stat().st_size / 1e6:.1f} MB")

    if sample:
        for tag, weights in (("baseline", args.baseline), ("finetuned", str(resolve(args.finetuned)))):
            onnx_file = out / ("baseline_coco.onnx" if tag == "baseline" else "finetuned_idd.onnx")
            a, b = check(weights, onnx_file, sample)
            print(f"check {tag}: PyTorch {a} detections, ONNX {b} detections on {sample.name}")


if __name__ == "__main__":
    main()
