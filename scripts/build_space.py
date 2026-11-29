"""Assemble a ready-to-upload Hugging Face Space (Docker) for the public demo.

    python scripts/build_space.py                         # writes build/hf_space/
    python scripts/build_space.py --baseline path/yolo11n.pt

The Space needs only what the demo uses, not the 22.8 GB dataset or the training code:

    demo/app.py  demo/samples/        the Streamlit app and its bundled validation images
    src/ ...                          the two small modules the app imports (config + drawing helpers)
    configs/ results/comparison.json  class names and the benchmark table shown on the page
    models/best.pt  yolo11n.pt        fine-tuned weights and the stock COCO weights
    Dockerfile requirements.txt README.md .gitattributes   generated here

Then upload the folder (see docs/DEPLOY_HF_SPACE.md):
    hf upload <user>/<space> build/hf_space . --repo-type=space
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# (source relative to the repo, destination relative to the Space root)
FILES = [
    "demo/app.py",
    "src/__init__.py", "src/data/__init__.py", "src/data/config.py",
    "src/visualization/__init__.py", "src/visualization/qualitative.py",
    "configs/class_mapping.yaml", "configs/dataset.yaml",
    "results/comparison.json",
    "models/best.pt",
]

README = """---
title: Indian Road Object Detection
emoji: 🚦
colorFrom: orange
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: COCO YOLO11n vs the same model fine-tuned on Indian roads (IDD)
---

# Indian Road Object Detection

Live comparison of a COCO-pretrained **YOLO11n** and the same model fine-tuned on the
**India Driving Dataset (IDD)**, on the same picture. Pick a sample image or upload your own.

Code, report and weights: {repo_url}

Images: India Driving Dataset (IDD), IIIT Hyderabad. Models: Ultralytics YOLO11n.
"""

DOCKERFILE = """FROM python:3.11-slim

# libgl1 / libglib2.0-0: OpenCV (pulled in by ultralytics) needs them even for CPU inference.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \\
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as a non-root user with id 1000.
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH \\
    PYTHONUNBUFFERED=1 \\
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \\
    YOLO_CONFIG_DIR=/tmp/Ultralytics
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

EXPOSE 7860
# XSRF protection and CORS are switched off because the Space page embeds the app in an iframe;
# with them on, the file upload is rejected (HTTP 403). Uploads are capped at 10 MB.
CMD ["streamlit", "run", "demo/app.py", \\
     "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", \\
     "--server.maxUploadSize=10", "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
"""

# CPU-only torch wheels (the default Linux wheel pulls ~2 GB of CUDA libraries the Space cannot use).
REQUIREMENTS = """--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.15.0
torchvision
ultralytics==8.3.253
streamlit==1.67.0
pandas
pillow
pyyaml
"""

# Tell git (and the Hub) to store weights through LFS if someone pushes with plain git.
GITATTRIBUTES = "*.pt filter=lfs diff=lfs merge=lfs -text\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="build/hf_space")
    ap.add_argument("--baseline", help="path of the stock COCO yolo11n.pt (default: looked up in the repo, "
                                       "else the Space downloads it on first run)")
    ap.add_argument("--repo-url", default="https://github.com/ADHIINSVY13/Indian_Road_Object_Detection")
    args = ap.parse_args()

    out = (REPO / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    if out.exists():
        shutil.rmtree(out)            # always rebuild from scratch: no stale files from an older build
    out.mkdir(parents=True)

    for rel in FILES:
        src = REPO / rel
        if not src.exists():
            sys.exit(f"missing {rel}")
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, out / rel)
    shutil.copytree(REPO / "demo" / "samples", out / "demo" / "samples")

    baseline = args.baseline or next((str(p) for p in (REPO / "yolo11n.pt", REPO / "models" / "yolo11n.pt") if p.exists()), None)
    if baseline and Path(baseline).exists():
        shutil.copy(baseline, out / "yolo11n.pt")
    else:
        print("note: no yolo11n.pt found; the Space will download it on its first start")

    (out / "README.md").write_text(README.format(repo_url=args.repo_url), encoding="utf-8")
    (out / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    (out / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (out / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf-8")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"built {out}  ({total / 1e6:.1f} MB)")
    for p in sorted(out.rglob("*")):
        if p.is_file() and "samples" not in p.parts:
            print(f"  {p.relative_to(out)}")
    print("  demo/samples/ (8 images + index.json)")


if __name__ == "__main__":
    main()
