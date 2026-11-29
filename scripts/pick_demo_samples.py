"""Pick a few validation images for the public web demo and copy them to demo/samples/.

    python scripts/pick_demo_samples.py

The online demo cannot ship the 22.8 GB dataset, so it bundles a handful of validation images.
They are chosen by a fixed rule with a fixed seed (nothing hand-picked for flattering results):

  * 4 images containing an autorickshaw (the class COCO cannot name), each from a different sequence
  * 1 image containing an animal
  * 1 image containing a truck
  * 1 most crowded image (most boxes)
  * 1 random image

`demo/samples/index.json` stores, for each file, the image name, the classes present and the box count,
so the demo can offer a "scene must contain" filter without reading label files at runtime.
Only validation images are used: the model never trained on them.
Images come from the India Driving Dataset (IDD), IIIT Hyderabad; keep that attribution wherever shown.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

# Make `src` importable when run directly as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.config import load_classes, load_yaml, resolve


def sequence_of(stem: str) -> str:
    """Name of the driving sequence an image belongs to (everything before the frame number)."""
    return stem.rsplit("__", 1)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--data-root", help="override yolo.root from the config")
    ap.add_argument("--out", default="demo/samples")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_yaml(resolve(args.config))
    names = [c.name for c in load_classes(resolve(cfg["class_mapping"]))]
    root = Path(args.data_root) if args.data_root else resolve(cfg["yolo"]["root"])
    labels, images = root / "labels" / "val", root / "images" / "val"
    if not labels.exists():
        sys.exit(f"No validation labels under {labels}")

    # stem -> (set of class ids, number of boxes)
    info: dict[str, tuple[set[int], int]] = {}
    for lf in sorted(labels.glob("*.txt")):
        ids = [int(line.split()[0]) for line in lf.read_text(encoding="utf-8").splitlines() if line.strip()]
        info[lf.stem] = (set(ids), len(ids))

    rng = random.Random(args.seed)
    chosen: list[tuple[str, str]] = []   # (stem, why)
    used_sequences: set[str] = set()

    def take(cls_name: str, count: int, why: str):
        """Pick `count` images containing the class, each from a not-yet-used sequence, 6-40 boxes."""
        cid = names.index(cls_name)
        pool = [s for s, (ids, n) in info.items() if cid in ids and 6 <= n <= 40
                and s not in {c for c, _ in chosen}]
        rng.shuffle(pool)
        for s in pool:
            if sequence_of(s) in used_sequences:
                continue
            chosen.append((s, why))
            used_sequences.add(sequence_of(s))
            if sum(1 for _, w in chosen if w == why) == count:
                break

    take("autorickshaw", 4, "autorickshaw")
    take("animal", 1, "animal")
    take("truck", 1, "truck")
    crowded = max((s for s in info if s not in {c for c, _ in chosen}), key=lambda s: info[s][1])
    chosen.append((crowded, "most crowded"))
    rest = [s for s in info if s not in {c for c, _ in chosen}]
    chosen.append((rng.choice(rest), "random"))

    out = resolve(args.out)
    if out.exists():
        shutil.rmtree(out)          # rebuild from scratch so removed picks do not linger
    out.mkdir(parents=True)
    index = []
    for stem, why in chosen:
        shutil.copy(images / f"{stem}.jpg", out / f"{stem}.jpg")
        ids, n = info[stem]
        index.append({"file": f"{stem}.jpg", "why_chosen": why, "boxes": n,
                      "classes": sorted(names[i] for i in ids)})
    (out / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    total_kb = sum(p.stat().st_size for p in out.glob("*.jpg")) / 1024
    print(f"copied {len(index)} images ({total_kb:.0f} KB) to {out}")
    for e in index:
        print(f"  {e['why_chosen']:<13} {e['boxes']:>3} boxes  {e['file']}")


if __name__ == "__main__":
    main()
