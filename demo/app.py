"""Live demo + project page: COCO-pretrained YOLO11n vs the same model fine-tuned on IDD.

    streamlit run demo/app.py

Left panel = stock COCO model (80 classes, never saw an Indian road).
Right panel = our IDD fine-tuned model (15 classes, includes autorickshaw).

The same file runs three ways:
  * on the laptop, with the converted dataset present  -> can also pick any validation image;
  * on the web (Hugging Face Space)                    -> bundled sample images + your own upload;
  * anywhere else                                      -> sample images + upload.

Optional environment variables:
    P07_DATA_ROOT   folder with images/val and labels/val   (default: yolo.root from configs/dataset.yaml)
    P07_BASELINE    path of the stock yolo11n.pt            (default: looked up, else downloaded by ultralytics)
    P07_FINETUNED   path of the fine-tuned weights           (default: models/best.pt)
    P07_REPO_URL    GitHub link shown on the page
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

# Make `src` importable when run with `streamlit run demo/app.py`.
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.config import load_classes, load_yaml, resolve
from src.visualization.qualitative import draw_boxes

REPO_URL = os.environ.get("P07_REPO_URL", "https://github.com/ADHIINSVY13/Indian_Road_Object_Detection")
MAX_SIDE = 1600   # uploaded photos are shrunk to this long side: keeps CPU time and memory small

st.set_page_config(page_title="Indian road detection", page_icon=":material/traffic:", layout="wide")


# ---------- cached loaders (heavy work runs once, not on every click) ----------
@st.cache_resource
def load_models(finetuned_path: str, baseline_path: str):
    """Load both models once and keep them in memory for every rerun."""
    from ultralytics import YOLO

    fine, base = YOLO(finetuned_path), YOLO(baseline_path)
    return fine, base, [base.names[i] for i in range(len(base.names))]


@st.cache_data
def index_val_labels(labels_dir: str, n_classes: int) -> dict[int, list[str]]:
    """class id -> stems of val images that contain it (reads the 10k tiny label files once)."""
    found: dict[int, list[str]] = {c: [] for c in range(n_classes)}
    for lf in sorted(Path(labels_dir).glob("*.txt")):
        ids = {int(line.split()[0]) for line in lf.read_text(encoding="utf-8").splitlines() if line.strip()}
        for c in ids:
            found[c].append(lf.stem)
    return found


@st.cache_data
def load_results(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def first_existing(*candidates: Path | str | None) -> str | None:
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    return None


def predict(model, image: Image.Image, conf: float):
    """[(class_id, (x1, y1, x2, y2), confidence), ...] for one image (CPU is fast enough for yolo11n)."""
    r = model.predict(image, conf=conf, imgsz=640, device="cpu", verbose=False)[0]
    return [(int(c), tuple(map(float, b)), float(s))
            for c, b, s in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]


# ---------- configuration ----------
cfg = load_yaml(resolve("configs/dataset.yaml"))
classes = load_classes(resolve(cfg["class_mapping"]))
idd_names = [c.name for c in classes]

data_root = Path(os.environ.get("P07_DATA_ROOT") or resolve(cfg["yolo"]["root"]))
val_images, val_labels = data_root / "images" / "val", data_root / "labels" / "val"
have_val = val_images.exists() and val_labels.exists()

samples_dir = REPO / "demo" / "samples"
sample_index = (json.loads((samples_dir / "index.json").read_text(encoding="utf-8"))
                if (samples_dir / "index.json").exists() else [])

fine_path = first_existing(os.environ.get("P07_FINETUNED"), REPO / "models" / "best.pt")
base_path = first_existing(os.environ.get("P07_BASELINE"), REPO / "yolo11n.pt", REPO / "models" / "yolo11n.pt") or "yolo11n.pt"
results_path = REPO / "results" / "comparison.json"
results = load_results(str(results_path)) if results_path.exists() else None

# ---------- header ----------
st.title("Can a model trained on Western roads read an Indian road?")
st.write("A COCO-pretrained **YOLO11n** versus the *same* model fine-tuned on the **India Driving Dataset (IDD)**, "
         "scored on the same 10,225 validation images. Only the training data differs.")

if results:
    rows = results["per_class"]
    # Same rule as the report: common classes the baseline can name, leaving out `train`
    # (almost no validation boxes, AP is 0 for both models).
    comparable = [r for r in rows if r["group"] == "common" and r["baseline_ap50_95"] is not None
                  and r["finetuned_ap50_95"] > 0]
    base_mean = sum(r["baseline_ap50_95"] for r in comparable) / len(comparable)
    fine_mean = sum(r["finetuned_ap50_95"] for r in comparable) / len(comparable)
    rick = next((r for r in rows if r["class"] == "autorickshaw"), None)
    with st.grid(3):
        st.metric(f"Mean AP50-95, {len(comparable)} common classes", f"{fine_mean:.3f}",
                  f"{fine_mean - base_mean:+.3f} vs COCO ({base_mean:.3f})", border=True)
        if rick:
            st.metric("Autorickshaw AP50-95", f"{rick['finetuned_ap50_95']:.3f}",
                      "COCO cannot name this class", delta_color="off", border=True)
        st.metric("Validation images", f"{results['baseline']['images']:,}",
                  "never used for training", delta_color="off", border=True)
st.link_button("Code, report and weights on GitHub", REPO_URL, icon=":material/code:")

if fine_path is None:
    st.error("Fine-tuned weights not found. Put them at models/best.pt or set P07_FINETUNED.")
    st.stop()

st.subheader("Try it")

# ---------- sidebar: what to show ----------
with st.sidebar:
    st.header("Picture")
    sources = (["Sample images"] if sample_index else []) + (["Local validation set"] if have_val else []) + ["Upload"]
    source = st.segmented_control("Source", sources, default=sources[0], label_visibility="collapsed")
    conf = st.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05,
                     help="Only detections at or above this confidence are drawn. 0.25 keeps the picture readable.")
    upload = None
    must_have = "any"
    if "pick" not in st.session_state:
        st.session_state.pick = 0
    if source == "Upload":
        upload = st.file_uploader("Road photo", type=["jpg", "jpeg", "png"],
                                  help="Processed in memory only; nothing is stored.")
    else:
        if source == "Sample images":
            present = sorted({c for e in sample_index for c in e["classes"]})
        else:
            by_class = index_val_labels(str(val_labels), len(idd_names))
            present = [n for i, n in enumerate(idd_names) if by_class[i]]
        options = ["any"] + present
        must_have = st.selectbox("Scene must contain", options,
                                 index=options.index("autorickshaw") if "autorickshaw" in options else 0,
                                 help="Pick 'autorickshaw' to see a class COCO has never heard of.")
        if st.button("New random image", icon=":material/shuffle:", width="stretch"):
            st.session_state.pick += 1
    st.caption("Models run on CPU. The picture is shown at the size the models see it.")

# ---------- choose the image ----------
image: Image.Image | None = None
caption = ""
if source == "Upload":
    if upload is not None:
        image = Image.open(upload).convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))
elif source == "Sample images":
    pool = [e for e in sample_index if must_have == "any" or must_have in e["classes"]]
    if pool:
        # First view = the first sample in the list (a clear scene); each click on the shuffle button
        # then draws a random one.
        pick = pool[0] if st.session_state.pick == 0 else random.Random(st.session_state.pick).choice(pool)
        image = Image.open(samples_dir / pick["file"]).convert("RGB")
        caption = f"Validation image `{pick['file']}` ({pick['boxes']} labelled objects)."
else:
    pool_stems = (sorted(p.stem for p in val_images.glob("*.jpg")) if must_have == "any"
                  else by_class[idd_names.index(must_have)])
    if pool_stems:
        stem = random.Random(st.session_state.pick).choice(pool_stems)
        image = Image.open(val_images / f"{stem}.jpg").convert("RGB")
        caption = f"Validation image `{stem}`."

if image is None:
    st.info("Upload a road photo in the sidebar to start.", icon=":material/upload:")
    st.stop()

# ---------- run both models ----------
with st.spinner("Running both models..."):
    fine, base, coco_names = load_models(fine_path, base_path)
    ft = predict(fine, image, conf)
    bs = predict(base, image, conf)

# ---------- the side-by-side ----------
left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.subheader("COCO baseline")
        st.caption("80 classes. Never saw an Indian road.")
        st.image(draw_boxes(image, bs, coco_names, f"COCO baseline ({len(bs)} detections)"),
                 alt="Picture with the stock COCO model's detections drawn on it", width="stretch")
        st.metric("Detections", len(bs), border=False)
        st.write(", ".join(f"{n} x{k}" for n, k in Counter(coco_names[c] for c, _, _ in bs).most_common()) or "nothing")
with right:
    with st.container(border=True):
        st.subheader("Fine-tuned on IDD")
        st.caption("15 classes, including autorickshaw.")
        st.image(draw_boxes(image, ft, idd_names, f"IDD fine-tuned ({len(ft)} detections)"),
                 alt="Same picture with the IDD fine-tuned model's detections drawn on it", width="stretch")
        st.metric("Detections", len(ft), border=False)
        st.write(", ".join(f"{n} x{k}" for n, k in Counter(idd_names[c] for c, _, _ in ft).most_common()) or "nothing")

if caption:
    st.caption(caption)

# ---------- the benchmark behind the demo ----------
if results:
    table = pd.DataFrame(results["per_class"])[["class", "group", "baseline_ap50_95", "finetuned_ap50_95", "delta"]]
    table.columns = ["class", "group", "COCO baseline AP50-95", "Fine-tuned AP50-95", "gain"]
    with st.expander("The numbers behind it (whole validation set, 10,225 images)"):
        st.caption("Empty baseline cell = COCO cannot name this class, so it is not scored (N/A, not zero).")
        st.dataframe(table, hide_index=True, width="stretch")

with st.expander("About this project and its limits"):
    st.markdown(
        "**Question.** How much does region-specific fine-tuning help, and does it help India-specific "
        "classes (autorickshaw) differently from common ones (car, bus)?\n\n"
        "**Method.** Same architecture (YOLO11n), same 10,225 validation images, same metrics (AP50-95). "
        "The stock model is scored only on classes it can actually name; classes it cannot name are reported "
        "as N/A, never as 0.\n\n"
        "**Honest limits.** Nano model, one run (one seed), 23 of 30 planned epochs (free Colab quota ended), "
        "and the checkpoint was chosen on the same validation split because the public IDD release has no test "
        "labels. Tiny objects in crowded scenes are still missed, and `caravan`, `trailer` and `train` have very "
        "few validation boxes, so their scores are not reliable.\n\n"
        "**Team.** Gaurav Rathore, Aryan Saini, Divyanshi Sahu."
    )

st.caption("Images: India Driving Dataset (IDD), IIIT Hyderabad. Models: Ultralytics YOLO11n. "
           "Uploaded photos are processed in memory and not stored.")
