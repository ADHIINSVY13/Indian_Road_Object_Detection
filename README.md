# P07: Object Detection on Unstructured Indian Roads

Deep learning project (team P07). Compares a COCO-pretrained YOLO detector with the same detector
fine-tuned on the India Driving Dataset (IDD) and asks how much region-specific fine-tuning helps on
India-specific classes compared with common classes.

Team: Aryan Saini, Divyanshi Sahu, Gaurav Rathore.

**Live demo and project page** (both models run in your browser, nothing to install):
https://gauravrathore96-indian-road-detection.static.hf.space

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
python -m pytest -q tests       # code self-test on tiny synthetic data
```

## Dataset pipeline
See [data/README.md](data/README.md). Short version:
```bash
python scripts/inspect_annotations.py
python scripts/prepare_dataset.py
python scripts/analyze_dataset.py
```
Class mapping: [docs/class_mapping.md](docs/class_mapping.md). Dataset findings: [docs/dataset_report.md](docs/dataset_report.md).

## Training
Training needs a CUDA GPU, and the project laptop has none, so it runs on a Colab T4.

```bash
python scripts/train_yolo.py --dry-run                       # validate the setup, train nothing
```

Full run: upload `data/idd_yolo_640.tar` to Drive, then open
`notebooks/02_train_colab.ipynb` (regenerate with `python scripts/make_train_notebook.py`). The same
entry point works anywhere:

```bash
python scripts/train_yolo.py --epochs 30 --batch 16 --name idd_yolo11n_e30
```

It writes `results/<name>_summary.json` with overall, per-class and per-group AP50-95. The per-group
numbers are the comparison this project is built on: common vs India-specific classes, COCO-pretrained
versus IDD-finetuned.

## Evaluation
Inference only, so this runs on CPU:

```bash
python scripts/evaluate.py --model models/best.pt --tag finetuned
python scripts/evaluate.py --model yolo11n.pt --tag coco_baseline --coco-baseline
python scripts/compare_evals.py
```

`--coco-baseline` is not the same task as the other run. A COCO model predicts 80 classes, so the IDD
val ground truth is translated into COCO ids first, and only for the classes the mapping calls a direct
match (`group: common` with exactly one `coco_id`). `rider->person` and `traffic sign->stop sign` are
excluded on purpose; `india_specific` classes are reported as N/A, never as 0.

Each run writes `results/eval_<tag>.json` in the same shape, and `compare_evals.py` folds them into
`results/comparison.json` plus `results/results_compare.png`. Full write-up: [docs/results_report.md](docs/results_report.md).

## Qualitative comparison and environment
```bash
python scripts/qualitative.py --finetuned models/best.pt --baseline yolo11n.pt   # results/qualitative/
python scripts/record_environment.py --tag local                                # results/environment_local.json
```
Side-by-side pictures (ground truth | COCO baseline | fine-tuned) from a seeded random sample, plus the
lowest-recall failure cases. Per-class precision and recall are in `results/eval_*.json` (`per_class_detail`).

## Project website and live demo
`web/` is a static page (HTML, CSS, JavaScript) that explains the project and runs both models in the
visitor's browser with ONNX Runtime Web, so hosting is free and nothing is uploaded anywhere.
Every number on it is read from `results/*.json` and `results/results.csv`, never typed by hand.

```bash
python scripts/export_onnx.py --baseline yolo11n.pt   # build/onnx/*.onnx, checked against PyTorch
python scripts/build_site.py                          # build/site/
hf upload <user>/<space> build/site . --repo-type space
```
Details: [docs/DEPLOY_HF_SPACE.md](docs/DEPLOY_HF_SPACE.md). A local Streamlit version is in `demo/app.py`
(`streamlit run demo/app.py`). The browser demo uses a fixed 640x640 ONNX input, so a picture can differ
from PyTorch by about one detection; this is stated on the page.

## Reading the code
[docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md) explains every script and module, the design decisions
behind them, and likely questions about the code.

## Repository layout
`configs/` configuration, `src/` library code, `scripts/` command-line entry points, `notebooks/` analysis, `web/` and `demo/` the project website and demo,
`results/` generated outputs, `docs/` and `report/` write-ups (the submission report is `report/P07_Report_ELCVIA.docx`, with a PDF copy). The dataset is never committed. The one exception among weights is `models/best.pt` (10.8 MB, the IDD fine-tuned YOLO11n checkpoint, epoch 23 of 30, used for every reported fine-tuned number), kept in the repo so the results can be reproduced. `yolo11n.pt` (COCO baseline) is downloaded automatically by Ultralytics on first use.

## Integrity rule
Every number or figure must come from an executed run; nothing is ever invented.
