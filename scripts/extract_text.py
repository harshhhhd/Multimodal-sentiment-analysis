

import argparse
import os
import re
import shutil
import sys
import time

import pandas as pd
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.ocr.local_ocr import IMG_EXT, OCREngine  # noqa: E402

CONFIG = {
    "english": {
        "csv": "data/raw/english_meme_labels.csv",
        "images": "data/raw/english_meme/images",
    },
    "hindi_hinglish": {
        "csv": "data/raw/hindi_hinglish_meme_labels.csv",
        "images": "data/raw/hindi_hinglish_meme",
    },
}
COLUMNS = ["image_name", "text_corrected", "overall_sentiment",
           "ocr_quality", "needs_review", "verified"]


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def is_true(v):
    return str(v).strip().lower() in {"1", "true", "yes", "y"}


def load_table(csv_path, images_dir):
    rows, extra = {}, []
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        extra = [c for c in df.columns if c not in COLUMNS]
        for rec in df.to_dict("records"):
            name = rec.get("image_name", "").strip()
            if not name:
                continue
            for c in COLUMNS:
                rec.setdefault(c, "")
            for c in ("text_corrected", "overall_sentiment"):
                if rec[c].strip().lower() == "nan":
                    rec[c] = ""
            rows[name] = rec
    if os.path.isdir(images_dir):
        for f in os.listdir(images_dir):
            if os.path.splitext(f)[1].lower() in IMG_EXT and f not in rows:
                rows[f] = {c: "" for c in COLUMNS}
                rows[f]["image_name"] = f
    return [rows[n] for n in sorted(rows, key=natural_key)], COLUMNS + extra


def save(rows, fields, path):
    tmp = path + ".tmp"
    pd.DataFrame(rows).reindex(columns=fields).fillna("").to_csv(
        tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)


_WORKER_ENGINE = None


def _init_worker(ds, fast, tessdata_dir, disable_tess, threads):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    try:
        import torch
        torch.set_num_threads(threads)
    except Exception:
        pass
    global _WORKER_ENGINE
    _WORKER_ENGINE = OCREngine(
        ds, fast=fast, tessdata_dir=tessdata_dir, disable_tess=disable_tess
    )


def _process_one(item):
    path, fname = item
    res = _WORKER_ENGINE.extract(path)
    return fname, res.text, res.quality, res.engine


def run(ds, args):
    cfg = CONFIG[ds]
    csv_path = args.csv or os.path.join(ROOT, cfg["csv"])
    images_dir = args.images or os.path.join(ROOT, cfg["images"])
    if not os.path.isdir(images_dir):
        print(f"Image folder not found: {images_dir}")
        return

    rows, fields = load_table(csv_path, images_dir)
    if os.path.exists(csv_path) and not os.path.exists(csv_path + ".bak"):
        shutil.copy2(csv_path, csv_path + ".bak")

    row_idx = {r["image_name"]: i for i, r in enumerate(rows)}

    end = args.start + args.limit if args.limit else None
    todo_rows = rows[args.start:end]

    work = []
    for row in todo_rows:
        if is_true(row["verified"]):
            continue
        if row["ocr_quality"] and not args.force:
            continue
        path = os.path.join(images_dir, row["image_name"])
        if not os.path.exists(path):
            row["needs_review"] = "1"
            continue
        work.append((path, row["image_name"]))

    print("=" * 65)
    print(f"  Local OCR -> {ds}  ({len(rows)} total, {len(work)} to process)")
    print(f"  Fast mode: {args.fast}  |  Tesseract: {args.tess}  |  Workers: {args.workers}")
    print("=" * 65)

    if not work:
        print("Nothing to do. Use --force to redo existing rows.")
        return

    t0 = time.time()
    processed = 0

    def _apply(fname, text, qual, eng_name):
        nonlocal processed
        i = row_idx[fname]
        if text:
            rows[i]["text_corrected"] = text
        rows[i]["ocr_quality"] = f"{qual:.3f}"
        if "ocr_engine" in rows[i]:
            rows[i]["ocr_engine"] = eng_name
        rows[i]["needs_review"] = (
            "1" if (qual < args.review_threshold or not rows[i]["text_corrected"]) else "0"
        )
        processed += 1
        if processed % 50 == 0:
            save(rows, fields, csv_path)
            elapsed = time.time() - t0
            rate = processed / elapsed
            remaining = (len(work) - processed) / rate / 60
            tqdm.write(f"  saved checkpoint ({processed}/{len(work)}) | {rate:.2f} img/s | "
                       f"~{remaining:.1f} min remaining")

    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        threads_per_worker = max(1, (os.cpu_count() or 4) // args.workers)
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(ds, args.fast, args.tessdata_dir, not args.tess, threads_per_worker),
        ) as pool:
            for fname, text, qual, eng_name in tqdm(
                pool.map(_process_one, work, chunksize=1), total=len(work), desc=ds, unit="img"
            ):
                _apply(fname, text, qual, eng_name)
    else:
        engine = OCREngine(ds, fast=args.fast, tessdata_dir=args.tessdata_dir,
                           disable_tess=not args.tess)
        for path, fname in tqdm(work, desc=ds, unit="img"):
            res = engine.extract(path)
            _apply(fname, res.text, res.quality, res.engine)

    save(rows, fields, csv_path)

    flagged = [r for r in rows if r["needs_review"] == "1"
               and not is_true(r["verified"])]
    review_path = os.path.splitext(csv_path)[0] + "_review.csv"
    pd.DataFrame(flagged).reindex(columns=fields).to_csv(
        review_path, index=False, encoding="utf-8")

    elapsed = time.time() - t0
    q_vals = [float(r["ocr_quality"]) for r in rows if r["ocr_quality"]]
    print(f"\nDone. {processed} images in {elapsed/60:.1f} min "
          f"({processed/elapsed:.2f} img/s) -> {csv_path}")
    print(f"{len(flagged)} flagged for review -> {review_path}")
    if q_vals:
        import statistics
        print(f"Quality: mean={statistics.mean(q_vals):.2f}  "
              f"median={statistics.median(q_vals):.2f}  "
              f"below threshold={sum(1 for v in q_vals if v < args.review_threshold)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["english", "hindi_hinglish", "all"],
                   default="hindi_hinglish")
    p.add_argument("--csv", default=None)
    p.add_argument("--images", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--fast", action="store_true",
                   help="2 image variants instead of 4 (2x faster)")
    p.add_argument("--tess", action="store_true",
                   help="enable Tesseract as an extra candidate (slower)")
    p.add_argument("--force", action="store_true",
                   help="re-OCR rows that already have ocr_quality")
    p.add_argument("--tessdata_dir", default="",
                   help="folder with eng/hin traineddata")
    p.add_argument("--review_threshold", type=float, default=0.80)
    p.add_argument("--workers", type=int, default=1,
                   help="number of parallel worker processes")
    args = p.parse_args()
    datasets = ["english", "hindi_hinglish"] if args.dataset == "all" else [args.dataset]
    for ds in datasets:
        run(ds, args)


if __name__ == "__main__":
    main()