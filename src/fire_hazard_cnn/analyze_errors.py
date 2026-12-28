"""Where does the detector fail? Missed objects and false boxes, grouped by box size.

Answers: "Does the model miss fire mainly when the fire is small?"

What it does:
  1. Runs the model on a test image list at one operating threshold.
  2. Matches predictions to ground truth (same class, IoU >= 0.5, like mAP50).
  3. Puts every box in a size group, measured as its side length in pixels
     *at the model's input size* (images are letterboxed to --imgsz, so a
     40 px flame in a 1920 px photo is only ~9 px to the model):
         small < 32 px  |  medium 32-96 px  |  large >= 96 px
  4. Prints recall and false boxes per class and size group, and writes:
         summary.json          the table as data
         boxes.csv             one row per box (TP / FP / FN) for your own analysis
         missed_<class>.jpg    crops of missed objects, smallest first
         false_<class>.jpg     crops of false boxes, most confident first

Run from the project root:

    uv run python -m fire_hazard_cnn.analyze_errors
    uv run python -m fire_hazard_cnn.analyze_errors --images official --conf 0.25
    uv run python -m fire_hazard_cnn.analyze_errors --weights runs/<name>/weights/best.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "yolo26n_dfire" / "weights" / "best.pt"
IMAGE_LISTS = {
    "clean": PROJECT_ROOT / "data" / "d-fire" / "_splits" / "clean_test.txt",
    "official": PROJECT_ROOT / "data" / "d-fire" / "data" / "test" / "images",
}

SIZE_GROUPS = (("small", 0, 32), ("medium", 32, 96), ("large", 96, math.inf))


@dataclass
class Box:
    image: str
    cls: str
    outcome: str        # TP (found), FN (missed), FP (false box)
    conf: float | None  # None for ground-truth boxes the model missed
    size_px: float      # side length at the model's input size
    size_group: str
    fp_kind: str        # for FP only: background / poor box / wrong class
    x1: float           # box corners, normalised 0..1
    y1: float
    x2: float
    y2: float
    image_path: str


# --------------------------------------------------------------------------- geometry

def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def side_at_model_input(box, img_w: int, img_h: int, imgsz: int) -> float:
    """sqrt(box area) in pixels after the image is scaled to fit imgsz."""
    w_px = (box[2] - box[0]) * img_w
    h_px = (box[3] - box[1]) * img_h
    scale = imgsz / max(img_w, img_h)
    return math.sqrt(max(w_px * h_px, 0.0)) * scale


def size_group(side: float) -> str:
    for name, lo, hi in SIZE_GROUPS:
        if lo <= side < hi:
            return name
    return SIZE_GROUPS[-1][0]


# --------------------------------------------------------------------------- data

def load_ground_truth(image_path: Path, names: dict[int, str]) -> list[tuple]:
    """YOLO label (class cx cy w h, normalised) -> (class, x1, y1, x2, y2)."""
    label = Path(str(image_path).replace("/images/", "/labels/")).with_suffix(".txt")
    boxes = []
    if label.exists():
        for line in label.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            c = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            boxes.append((names[c], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return boxes


def match_image(preds, gts, iou_thr: float):
    """Greedy matching per class, most confident prediction first (as in mAP).

    Returns (matched pred indices, matched gt indices)."""
    matched_p, matched_g = set(), set()
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i][1]):
        p_cls, _, *p_box = preds[pi]
        best, best_iou = None, iou_thr
        for gi, (g_cls, *g_box) in enumerate(gts):
            if gi in matched_g or g_cls != p_cls:
                continue
            o = iou(p_box, g_box)
            if o >= best_iou:
                best, best_iou = gi, o
        if best is not None:
            matched_p.add(pi)
            matched_g.add(best)
    return matched_p, matched_g


def false_box_kind(p_cls: str, p_box, gts) -> str:
    """Why is this prediction wrong?"""
    same = [iou(p_box, g[1:]) for g in gts if g[0] == p_cls]
    other = [iou(p_box, g[1:]) for g in gts if g[0] != p_cls]
    if other and max(other) >= 0.5:
        return "wrong class"      # right place, called smoke instead of fire (or vice versa)
    if same and max(same) >= 0.1:
        return "poor box"         # near a real object, but too loose / duplicate
    return "background"           # nothing labelled there (look-alike or missing label)


# --------------------------------------------------------------------------- report

def summarize(boxes: list[Box], classes: list[str]) -> dict:
    out = {}
    for cls in classes:
        per = {}
        n_gt_total = sum(1 for b in boxes if b.cls == cls and b.outcome in ("TP", "FN"))
        for group, _, _ in SIZE_GROUPS:
            tp = sum(1 for b in boxes if b.cls == cls and b.size_group == group and b.outcome == "TP")
            fn = sum(1 for b in boxes if b.cls == cls and b.size_group == group and b.outcome == "FN")
            fps = [b for b in boxes if b.cls == cls and b.size_group == group and b.outcome == "FP"]
            n_gt = tp + fn
            per[group] = {
                "real_boxes": n_gt,
                "share_of_class": round(n_gt / n_gt_total, 3) if n_gt_total else None,
                "found": tp,
                "missed": fn,
                "recall": round(tp / n_gt, 3) if n_gt else None,
                "false_boxes": len(fps),
                "false_box_kinds": {
                    k: sum(1 for b in fps if b.fp_kind == k)
                    for k in ("background", "poor box", "wrong class")
                },
            }
        out[cls] = per
    return out


def print_table(summary: dict) -> None:
    header = (f"{'class':6} {'size':7} {'real':>6} {'share':>6} {'found':>6} {'missed':>7} "
              f"{'recall':>7} {'false':>6}   false box kinds (background / poor box / wrong class)")
    print("\n" + header + "\n" + "-" * len(header))
    for cls, groups in summary.items():
        for group, s in groups.items():
            share = f"{s['share_of_class']:.0%}" if s["share_of_class"] is not None else "-"
            recall = f"{s['recall']:.3f}" if s["recall"] is not None else "-"
            k = s["false_box_kinds"]
            print(f"{cls:6} {group:7} {s['real_boxes']:>6} {share:>6} {s['found']:>6} {s['missed']:>7} "
                  f"{recall:>7} {s['false_boxes']:>6}   "
                  f"{k['background']} / {k['poor box']} / {k['wrong class']}")
        print()


def crop_tile(b: Box, tile: int = 128) -> np.ndarray:
    """Box with surrounding context, box outline drawn, resized to a square tile."""
    img = cv2.imread(b.image_path)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = b.x1 * w, b.y1 * h, b.x2 * w, b.y2 * h
    bw, bh = x2 - x1, y2 - y1
    pad = max(bw, bh) * 0.75 + 16  # context around the box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(bw, bh) / 2 + pad
    X1, Y1 = int(max(0, cx - half)), int(max(0, cy - half))
    X2, Y2 = int(min(w, cx + half)), int(min(h, cy + half))
    crop = img[Y1:Y2, X1:X2].copy()
    color = (0, 0, 255) if b.outcome == "FP" else (0, 200, 255)
    cv2.rectangle(crop, (int(x1 - X1), int(y1 - Y1)), (int(x2 - X1), int(y2 - Y1)), color, 2)
    crop = cv2.resize(crop, (tile, tile))
    caption = f"{b.size_group[0].upper()} {b.size_px:.0f}px"
    if b.conf is not None:
        caption += f" {b.conf:.2f}"
    cv2.rectangle(crop, (0, tile - 16), (tile, tile), (0, 0, 0), -1)
    cv2.putText(crop, caption, (3, tile - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    return crop


def contact_sheet(boxes: list[Box], path: Path, title: str, cols: int = 8, tile: int = 128) -> None:
    if not boxes:
        return
    tiles = [crop_tile(b, tile) for b in boxes]
    while len(tiles) % cols:
        tiles.append(np.zeros((tile, tile, 3), np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    banner = np.zeros((28, grid.shape[1], 3), np.uint8)
    cv2.putText(banner, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.imwrite(str(path), np.vstack([banner, grid]), [cv2.IMWRITE_JPEG_QUALITY, 88])


# --------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description="Missed objects and false boxes, grouped by size.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--images", default="clean",
                        help="'clean', 'official', or a folder / .txt list of images")
    parser.add_argument("--conf", type=float, default=0.30, help="operating confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU needed for a match (0.5 = mAP50)")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--device", default=None, help="mps | cpu (default: Ultralytics picks)")
    parser.add_argument("--sheet-classes", nargs="+", default=["fire"],
                        help="classes to make contact sheets for")
    parser.add_argument("--max-crops", type=int, default=64, help="crops per contact sheet")
    parser.add_argument("--out", type=Path, default=None,
                        help="output folder (default: runs/<run>/error_analysis_<images>)")
    args = parser.parse_args()

    from ultralytics import YOLO  # imported here so --help is instant

    source = IMAGE_LISTS.get(args.images, Path(args.images))
    weights = args.weights.resolve()
    out = args.out or weights.parent.parent / f"error_analysis_{args.images if args.images in IMAGE_LISTS else 'custom'}"
    out.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights))
    names = model.names
    classes = [names[i] for i in sorted(names)]
    print(f"model={weights}\nimages={source}\nconf={args.conf} iou={args.iou} imgsz={args.imgsz}")

    boxes: list[Box] = []
    n_images = 0
    for r in model.predict(str(source), imgsz=args.imgsz, conf=args.conf, device=args.device,
                           stream=True, verbose=False):
        n_images += 1
        img_h, img_w = r.orig_shape
        preds = [(names[int(c)], float(p), *b)
                 for c, p, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn.tolist())]
        gts = load_ground_truth(Path(r.path), names)
        matched_p, matched_g = match_image(preds, gts, args.iou)

        def add(cls, outcome, conf, box, kind=""):
            side = side_at_model_input(box, img_w, img_h, args.imgsz)
            boxes.append(Box(Path(r.path).name, cls, outcome, conf, round(side, 1), size_group(side),
                             kind, *[round(v, 4) for v in box], r.path))

        for gi, (g_cls, *g_box) in enumerate(gts):
            add(g_cls, "TP" if gi in matched_g else "FN", None, g_box)
        for pi, (p_cls, p_conf, *p_box) in enumerate(preds):
            if pi not in matched_p:
                add(p_cls, "FP", round(p_conf, 3), p_box, false_box_kind(p_cls, p_box, gts))
        if n_images % 500 == 0:
            print(f"  {n_images} images ...")

    summary = summarize(boxes, classes)
    print_table(summary)

    (out / "summary.json").write_text(json.dumps(
        {"weights": str(weights), "images": str(source), "n_images": n_images, "conf": args.conf,
         "iou": args.iou, "imgsz": args.imgsz,
         "size_groups_px": {n: [lo, hi if hi != math.inf else None] for n, lo, hi in SIZE_GROUPS},
         "by_class": summary}, indent=2))
    with (out / "boxes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(boxes[0]))) if boxes else None
        if writer:
            writer.writeheader()
            writer.writerows(asdict(b) for b in boxes)

    for cls in args.sheet_classes:
        missed = sorted((b for b in boxes if b.cls == cls and b.outcome == "FN"), key=lambda b: b.size_px)
        false = sorted((b for b in boxes if b.cls == cls and b.outcome == "FP"), key=lambda b: -(b.conf or 0))
        contact_sheet(missed[:args.max_crops], out / f"missed_{cls}.jpg",
                      f"MISSED {cls} ({len(missed)} total) - smallest first. Caption: size group, px at model input")
        contact_sheet(false[:args.max_crops], out / f"false_{cls}.jpg",
                      f"FALSE {cls} boxes ({len(false)} total) - most confident first. Caption: size, px, confidence")

    print(f"Saved to {out}:")
    for p in sorted(out.iterdir()):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
