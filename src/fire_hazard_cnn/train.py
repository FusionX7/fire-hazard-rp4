"""Train a YOLO26n fire & smoke detector on D-Fire and report two test scores.

Steps:
  1. Download D-Fire from Kaggle (skipped if already there).
  2. Build a "clean" test subset: official test images with no near-duplicate
     in the training set (about 40% of the official test set are near-copies
     of training frames).
  3. Fine-tune YOLO26n on the official train split, using the official val split.
  4. Evaluate best.pt on the full official test set (comparable with published
     D-Fire results) and on the clean subset (a more honest estimate).

Run from the project root:

    uv run python -m fire_hazard_cnn.train --epochs 2 --fraction 0.05   # quick dry run
    uv run python -m fire_hazard_cnn.train                              # full run
    uv run python -m fire_hazard_cnn.train --weights runs/<name>/weights/best.pt   # evaluate only

Kaggle access: if the download asks for credentials, create an API token in
your Kaggle account settings and save it as ~/.kaggle/kaggle.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from contextlib import contextmanager
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import cv2
import kagglehub
import numpy as np
import yaml

# Must be set before PyTorch is first imported. Nothing above imports torch;
# ultralytics (which does) is imported inside the functions that need it.
# Lets the few operations MPS lacks fall back to the CPU instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

log = logging.getLogger(__name__)

# The Kaggle copy linked from the official D-Fire README
# (github.com/gaia-solutions-on-demand/DFireDataset, "Kaggle version ready to use").
KAGGLE_DATASET = "sayedgamal99/smoke-fire-detection-yolo"

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # src/fire_hazard_cnn/train.py -> project root
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "d-fire"
DATA_YAML = PROJECT_ROOT / "data.yaml"
RUNS_DIR = PROJECT_ROOT / "runs"

# Written only after a download finishes, so an interrupted download is
# retried instead of being mistaken for a complete dataset.
DONE_MARKER = ".download_complete"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Fire-specific augmentation; everything else uses Ultralytics defaults.
AUGMENTATION = {
    "hsv_h": 0.005,  # colour is a key flame cue: keep hue shifts tiny
    "flipud": 0.0,   # smoke rises: never flip vertically
    "fliplr": 0.5,   # left/right doesn't matter for fire
}


# --------------------------------------------------------------------------- stopwatch

def fmt_duration(seconds: float) -> str:
    """1234.5 -> '0:20:34'"""
    s = int(round(seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


class Stopwatch:
    """Times each stage of the script ("laps") plus the total.

        sw = Stopwatch()
        with sw.lap("train"):
            ...
        sw.report()
    """

    def __init__(self) -> None:
        self.started_at = datetime.now()
        self._t0 = time.perf_counter()  # monotonic: unaffected by clock changes
        self.laps: dict[str, float] = {}

    @contextmanager
    def lap(self, name: str):
        start = time.perf_counter()
        log.info("[stopwatch] %s started", name)
        try:
            yield
        finally:  # recorded even if the stage fails or you press Ctrl+C
            self.laps[name] = time.perf_counter() - start
            log.info("[stopwatch] %s took %s", name, fmt_duration(self.laps[name]))

    @property
    def total(self) -> float:
        return time.perf_counter() - self._t0

    def as_dict(self) -> dict:
        return {
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "laps_s": {k: round(v, 1) for k, v in self.laps.items()},
            "total_s": round(self.total, 1),
        }

    def report(self) -> None:
        print(f"\nStopwatch (started {self.started_at:%Y-%m-%d %H:%M:%S}, "
              f"finished {datetime.now():%Y-%m-%d %H:%M:%S})")
        for name, seconds in self.laps.items():
            print(f"  {name:<22}{fmt_duration(seconds):>10}")
        print(f"  {'total':<22}{fmt_duration(self.total):>10}")


def epochs_completed(run_dir: Path) -> int:
    """Number of finished epochs, from the run's results.csv (one row per epoch)."""
    csv = run_dir / "results.csv"
    if not csv.exists():
        return 0
    return max(0, len(csv.read_text().strip().splitlines()) - 1)


# --------------------------------------------------------------------------- download

def download_dfire(dest: Path = DEFAULT_DATA_DIR, force: bool = False) -> Path:
    """Download D-Fire from Kaggle into ``dest``; skip if it's already there."""
    dest = dest.resolve()
    marker = dest / DONE_MARKER
    if marker.exists() and not force:
        log.info("D-Fire already downloaded at %s (use --force-download to download again)", dest)
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s from Kaggle into %s (roughly 2.5 GB) ...", KAGGLE_DATASET, dest)
    path = Path(
        kagglehub.dataset_download(KAGGLE_DATASET, output_dir=str(dest), force_download=force)
    )
    marker.write_text(f"{KAGGLE_DATASET}\n")
    log.info("Download complete: %s", path)
    return path


# --------------------------------------------------------------------------- clean test subset

def load_data_config(data_yaml: Path) -> dict:
    """Read data.yaml and resolve split paths the way Ultralytics does when there is no `path:` key."""
    cfg = yaml.safe_load(data_yaml.read_text())
    root = Path(cfg.get("path") or data_yaml.parent)
    for split in ("train", "val", "test"):
        if split in cfg:
            cfg[split] = str((root / cfg[split]).resolve())
    return cfg


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def dhash(path: Path) -> int:
    """64-bit difference hash: shrink to 9x8 grayscale, record whether each pixel
    is brighter than its left neighbour. Near-identical images get near-identical bits."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise OSError(f"unreadable image: {path}")
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def hash_images(paths: list[Path], workers: int) -> np.ndarray:
    with Pool(workers) as pool:
        return np.array(pool.map(dhash, paths, chunksize=128), dtype=np.uint64)


def popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):  # numpy >= 2.0
        return np.bitwise_count(x)
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)


def min_hamming(query: np.ndarray, reference: np.ndarray, chunk: int = 512) -> np.ndarray:
    """For each query hash, the fewest differing bits to any reference hash."""
    out = np.empty(len(query), dtype=np.int64)
    for start in range(0, len(query), chunk):
        block = query[start:start + chunk]
        out[start:start + chunk] = popcount(block[:, None] ^ reference[None, :]).min(axis=1)
    return out


def build_clean_test(data_yaml: Path, out_dir: Path, max_bits: int, workers: int,
                     force: bool = False) -> tuple[Path, dict]:
    """Write a data yaml whose test split only contains official test images
    that have no near-duplicate in the training split.

    ``max_bits``: images whose hashes differ by at most this many of 64 bits
    count as near-duplicates. 6 is deliberately strict: it also drops a few
    test images that merely look similar to a training image, which only makes
    the clean set smaller, never leakier.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_yaml = out_dir / "clean_test.yaml"
    stats_file = out_dir / "clean_test_stats.json"
    if clean_yaml.exists() and stats_file.exists() and not force:
        stats = json.loads(stats_file.read_text())
        if stats.get("max_bits") == max_bits:
            log.info("Using existing clean test subset (%d images): %s", stats["clean_images"], clean_yaml)
            return clean_yaml, stats

    cfg = load_data_config(data_yaml)
    train_imgs = list_images(Path(cfg["train"]))
    test_imgs = list_images(Path(cfg["test"]))
    log.info("Hashing %d train and %d test images to find near-duplicates ...",
             len(train_imgs), len(test_imgs))
    dist = min_hamming(hash_images(test_imgs, workers), hash_images(train_imgs, workers))
    clean = [p for p, d in zip(test_imgs, dist) if d > max_bits]

    # Ultralytics accepts a .txt list of image paths and finds each label by
    # swapping /images/ for /labels/ in the path.
    clean_list = out_dir / "clean_test.txt"
    clean_list.write_text("\n".join(str(p) for p in clean) + "\n")
    clean_cfg = {
        "train": cfg["train"],
        "val": cfg["val"],
        "test": str(clean_list),
        "names": cfg["names"],
    }
    clean_yaml.write_text(yaml.safe_dump(clean_cfg, sort_keys=False))

    stats = {
        "max_bits": max_bits,
        "official_test_images": len(test_imgs),
        "clean_images": len(clean),
        "removed_near_duplicates": len(test_imgs) - len(clean),
        "removed_pct": round(100 * (len(test_imgs) - len(clean)) / len(test_imgs), 1),
    }
    stats_file.write_text(json.dumps(stats, indent=2))
    log.info("Clean test subset: %d of %d images kept (%s%% removed as near-duplicates of train)",
             len(clean), len(test_imgs), stats["removed_pct"])
    return clean_yaml, stats


# --------------------------------------------------------------------------- train & evaluate

def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def train(args: argparse.Namespace, device: str) -> Path:
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        fraction=args.fraction,
        device=device,
        workers=args.workers,
        seed=0,
        project=str(RUNS_DIR),
        name=args.name,
        **AUGMENTATION,
    )
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    log.info("Best weights: %s", best)
    return best


def evaluate(weights: Path, data_yaml: Path, label: str, args: argparse.Namespace,
             device: str, save_dir: Path) -> dict:
    from ultralytics import YOLO

    m = YOLO(str(weights)).val(
        data=str(data_yaml), split="test", imgsz=args.imgsz, batch=args.batch,
        device=device, project=str(save_dir), name=f"test_{label}", exist_ok=True,
    )
    per_class = {
        m.names[int(c)]: {
            "precision": float(m.box.p[i]),
            "recall": float(m.box.r[i]),
            "AP50": float(m.box.ap50[i]),
            "AP50-95": float(m.box.ap[i]),
        }
        for i, c in enumerate(m.box.ap_class_index)
    }
    return {
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "mAP50": float(m.box.map50),
        "mAP50-95": float(m.box.map),
        "per_class": per_class,
    }


def print_report(results: dict) -> None:
    rows = [("official test", results["official_test"]), ("clean test", results["clean_test"])]
    header = f"{'':15}{'images':>8}{'P':>7}{'R':>7}{'mAP50':>8}{'mAP50-95':>10}{'AP50 smoke':>12}{'AP50 fire':>11}"
    print("\n" + header + "\n" + "-" * len(header))
    for name, r in rows:
        pc = r["per_class"]
        print(f"{name:15}{r['images']:>8}{r['precision']:>7.3f}{r['recall']:>7.3f}{r['mAP50']:>8.3f}"
              f"{r['mAP50-95']:>10.3f}{pc.get('smoke', {}).get('AP50', float('nan')):>12.3f}"
              f"{pc.get('fire', {}).get('AP50', float('nan')):>11.3f}")
    gap = results["official_test"]["mAP50"] - results["clean_test"]["mAP50"]
    print(f"\nmAP50 gap (official - clean): {gap:+.3f}  "
          "-> how much the official score benefits from near-duplicate test images.")


# --------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train YOLO26n on D-Fire and report official and clean test scores.")
    parser.add_argument("--model", default="yolo26n.pt", help="starting weights (COCO-pretrained)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=416, help="D-Fire images are 416x416")
    parser.add_argument("--batch", type=int, default=32, help="lower to 16 if memory runs out")
    parser.add_argument("--patience", type=int, default=20, help="stop after this many epochs without val improvement")
    parser.add_argument("--fraction", type=float, default=1.0, help="share of training images to use (dry runs)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto", help="auto | mps | cpu | 0")
    parser.add_argument("--name", default="yolo26n_dfire", help="run folder name under runs/")
    parser.add_argument("--weights", type=Path, help="skip training and evaluate these weights")
    parser.add_argument("--dup-bits", type=int, default=6,
                        help="max differing hash bits (of 64) for a test image to count as a near-duplicate")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sw = Stopwatch()

    try:
        # 1. data
        with sw.lap("download"):
            download_dfire(args.data_dir, force=args.force_download)
        with sw.lap("clean test subset"):
            clean_yaml, clean_stats = build_clean_test(
                DATA_YAML, args.data_dir / "_splits", max_bits=args.dup_bits, workers=args.workers)

        # 2. train (unless evaluating existing weights)
        device = pick_device(args.device)
        log.info("Device: %s", device)
        if args.weights:
            best = args.weights.resolve()
        else:
            with sw.lap("train"):
                best = train(args, device)
        save_dir = best.parent.parent  # runs/<name>/

        # 3. two test scores
        with sw.lap("evaluate official test"):
            official = evaluate(best, DATA_YAML, "official", args, device, save_dir)
        with sw.lap("evaluate clean test"):
            clean = evaluate(best, clean_yaml, "clean", args, device, save_dir)
    finally:
        sw.report()  # printed even if a stage crashes or you stop it with Ctrl+C

    official["images"] = clean_stats["official_test_images"]
    clean["images"] = clean_stats["clean_images"]
    timings = sw.as_dict()
    if "train" in sw.laps:
        n_epochs = epochs_completed(save_dir)
        timings["epochs_completed"] = n_epochs
        if n_epochs:
            timings["train_s_per_epoch"] = round(sw.laps["train"] / n_epochs, 1)
            print(f"  {n_epochs} epochs -> {fmt_duration(sw.laps['train'] / n_epochs)} per epoch "
                  "(includes the per-epoch validation)")

    results = {
        "weights": str(best),
        "imgsz": args.imgsz,
        "device": device,
        "official_test": official,
        "clean_test": clean,
        "clean_test_stats": clean_stats,
        "timings": timings,
    }
    out = save_dir / "test_scores.json"
    out.write_text(json.dumps(results, indent=2))
    print_report(results)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
