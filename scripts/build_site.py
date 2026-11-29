"""Assemble the public project web page (a static site) into build/site/.

    python scripts/export_onnx.py --baseline yolo11n.pt          # once: makes build/onnx/*.onnx
    python scripts/build_site.py                                 # writes build/site/
    python scripts/build_site.py --linkedin https://www.linkedin.com/in/<you>/

The page is plain HTML, CSS and JavaScript (web/): no server and no framework. The two models run in the
visitor's browser through ONNX Runtime Web, so hosting is free anywhere that serves static files
(a Hugging Face Static Space, GitHub Pages, ...).

Every number on the page comes from files that the pipeline wrote (results/comparison.json,
results/eda/eda_stats.json, results/results.csv, results/qualitative/index.json), collected here into
build/site/data.json. Nothing is typed into the page by hand, so it cannot disagree with the report.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

DEFAULT_BASE_URL = "https://gauravrathore96-indian-road-detection.static.hf.space"
DEFAULT_GITHUB = "https://github.com/ADHIINSVY13/Indian_Road_Object_Detection"

README = """---
title: Indian Road Object Detection
emoji: 🚦
colorFrom: red
colorTo: blue
sdk: static
pinned: false
short_description: "YOLO11n on Indian roads, COCO vs fine-tuned, live demo"
---

# Indian Road Object Detection

A COCO-pretrained YOLO11n versus the same model fine-tuned on the India Driving Dataset (IDD).
Open the page to run both models live in your browser.

Code, report and weights: {github}
"""

GITATTRIBUTES = "*.onnx filter=lfs diff=lfs merge=lfs -text\n"


def read_json(rel: str) -> dict:
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def build_data() -> dict:
    """Collect every number the page shows from the pipeline's own result files."""
    cmp = read_json("results/comparison.json")
    eda = read_json("results/eda/eda_stats.json")
    env = read_json("results/environment_colab_t4.json")
    qual = read_json("results/qualitative/index.json")
    rows = cmp["per_class"]

    # Same rule as the report: common classes the baseline can name, leaving out `train`
    # (almost no validation boxes; AP is 0 for both models).
    comparable = [r for r in rows if r["group"] == "common" and r["baseline_ap50_95"] is not None
                  and r["finetuned_ap50_95"] > 0]
    base_mean = sum(r["baseline_ap50_95"] for r in comparable) / len(comparable)
    fine_mean = sum(r["finetuned_ap50_95"] for r in comparable) / len(comparable)
    rick = next(r for r in rows if r["class"] == "autorickshaw")

    train_img, val_img = eda["images_per_split"]["train"], eda["images_per_split"]["val"]
    train_box, val_box = eda["boxes_per_split"]["train"], eda["boxes_per_split"]["val"]
    share = eda["group_share_of_boxes"]["val"]
    no_coco_share = (share["ambiguous"] + share["india_specific"]) / val_box

    with open(REPO / "results/results.csv", newline="", encoding="utf-8") as f:
        curve = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f) if r.get("epoch")]
    hours = float(curve[-1]["time"]) / 3600
    best = max(float(r["metrics/mAP50-95(B)"]) for r in curve)
    # planned epochs come from the Colab notebook generator, not from memory
    planned = int(re.search(r"EPOCHS\s*=\s*(\d+)", (REPO / "scripts/make_train_notebook.py").read_text(encoding="utf-8")).group(1))

    small = lambda items: sum(1 for e in items if e["median_gt_box_area_fraction"] < 0.001)
    return {
        "headline": {"base_mean": base_mean, "fine_mean": fine_mean, "n_classes": len(comparable),
                     "rickshaw": rick["finetuned_ap50_95"], "no_coco_share": no_coco_share},
        "dataset": {"train_images": train_img, "val_images": val_img, "total_images": train_img + val_img,
                    "train_boxes": train_box, "val_boxes": val_box, "total_boxes": train_box + val_box},
        "training": {"epochs": len(curve), "planned": planned, "hours": hours,
                     "best_map50_95": best, "gpu": env["gpu"]},
        "qualitative": {"failure_small": small(qual["failure"]), "random_small": small(qual["random"])},
        "per_class": rows,
    }


def make_og_image(sample: Path, out: Path) -> None:
    """1200 x 630 link-preview picture: a sample road scene under a dark band with the page title."""
    from PIL import Image, ImageDraw, ImageFont

    W, H = 1200, 630
    img = Image.open(sample).convert("RGB")
    k = max(W / img.width, H / img.height)
    img = img.resize((round(img.width * k), round(img.height * k)))
    left, top = (img.width - W) // 2, (img.height - H) // 2
    img = img.crop((left, top, left + W, top + H))
    band = Image.new("RGBA", (W, 250), (20, 20, 19, 215))
    img = img.convert("RGBA")
    img.alpha_composite(band, (0, H - 250))
    d = ImageDraw.Draw(img)

    def font(size, bold=True):
        for name in ("arialbd.ttf" if bold else "arial.ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return ImageFont.load_default()

    d.text((56, H - 225), "Can a model trained on Western roads", font=font(50), fill="white")
    d.text((56, H - 160), "read an Indian road?", font=font(50), fill="#ff8a4c")
    d.text((56, H - 78), "COCO YOLO11n vs fine-tuned on IDD  |  live demo in your browser", font=font(28, False), fill="#d9d7cf")
    out.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out, quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="build/site")
    ap.add_argument("--onnx", default="build/onnx", help="folder written by scripts/export_onnx.py")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="public address of the page (for link previews)")
    ap.add_argument("--github", default=DEFAULT_GITHUB)
    ap.add_argument("--linkedin", default="", help="LinkedIn profile URL; the button is left out when empty")
    args = ap.parse_args()

    out = REPO / args.out
    onnx = REPO / args.onnx
    for need in ("baseline_coco.onnx", "finetuned_idd.onnx", "classes.json"):
        if not (onnx / need).exists():
            sys.exit(f"missing {onnx / need}: run scripts/export_onnx.py first")

    if out.exists():
        shutil.rmtree(out)                       # always rebuild from scratch so nothing stale is uploaded
    (out / "assets" / "qualitative").mkdir(parents=True)
    (out / "models").mkdir()

    # --- page files, with the few placeholders filled in
    linkedin_btn = f'<a class="btn" href="{args.linkedin}" target="_blank" rel="noopener">LinkedIn</a>' if args.linkedin else ""
    linkedin_foot = f'<a href="{args.linkedin}" target="_blank" rel="noopener">LinkedIn</a>' if args.linkedin else ""
    html = (REPO / "web/index.html").read_text(encoding="utf-8")
    for key, value in (("{{BASE_URL}}", args.base_url.rstrip("/")), ("{{GITHUB_URL}}", args.github),
                       ("<!--LINKEDIN-->", linkedin_btn), ("<!--LINKEDIN_FOOTER-->", linkedin_foot)):
        html = html.replace(key, value)
    (out / "index.html").write_text(html, encoding="utf-8")
    for name in ("style.css", "app.js"):
        shutil.copy(REPO / "web" / name, out / name)

    # --- data, models, pictures
    (out / "data.json").write_text(json.dumps(build_data(), indent=1), encoding="utf-8")
    for name in ("baseline_coco.onnx", "finetuned_idd.onnx", "classes.json"):
        shutil.copy(onnx / name, out / "models" / name)
    shutil.copytree(REPO / "demo" / "samples", out / "assets" / "samples")
    for rel, dest in (("results/training_curve.png", "training_curve.png"),
                      ("results/eval_plots/finetuned/confusion_matrix_normalized.png", "confusion_matrix_normalized.png"),
                      ("results/eval_plots/finetuned/BoxPR_curve.png", "BoxPR_curve.png"),
                      ("results/qualitative/random_00.jpg", "qualitative/random_00.jpg"),
                      ("results/qualitative/failure_00.jpg", "qualitative/failure_00.jpg")):
        shutil.copy(REPO / rel, out / "assets" / dest)
    first_sample = sorted((REPO / "demo" / "samples").glob("*.jpg"))[0]
    make_og_image(first_sample, out / "assets" / "og.jpg")

    (out / "README.md").write_text(README.format(github=args.github), encoding="utf-8")
    (out / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf-8")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"built {out}  ({total / 1e6:.1f} MB, {sum(1 for p in out.rglob('*') if p.is_file())} files)")
    print(f"  linkedin button: {'yes' if args.linkedin else 'no (pass --linkedin <url> to add it)'}")


if __name__ == "__main__":
    main()
