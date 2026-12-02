
import argparse
import glob
import os
import re
import shutil
import unicodedata

import pandas as pd

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
SAFE = re.compile(r"^[A-Za-z0-9_.-]+$")


def key(name):
    n = unicodedata.normalize("NFKC", str(name))
    return " ".join(n.split()).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="data/raw/hindi_hinglish_meme")
    ap.add_argument("--prefix", default="hindi_hinglish_meme/", help="path prefix used inside combined_labels.csv")
    args = ap.parse_args()

    files = [f for f in os.listdir(args.folder) if os.path.splitext(f)[1].lower() in IMG_EXT]
    bad = sorted(f for f in files if not SAFE.match(f))
    print(f"{len(bad)} images with unsafe names")
    mapping, n = {}, 0
    existing = set(files)
    for f in bad:
        while True:
            n += 1
            new = f"wa_{n:03d}{os.path.splitext(f)[1].lower()}"
            if new not in existing:
                break
        os.rename(os.path.join(args.folder, f), os.path.join(args.folder, new))
        existing.add(new)
        mapping[key(f)] = new
        print(f"  {f!r} -> {new}")

    csvs = glob.glob("data/raw/*.csv")
    for p in csvs:
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        if "image_name" not in df.columns:
            continue
        changed = 0

        def fix(v):
            nonlocal changed
            pre = args.prefix if args.prefix and v.startswith(args.prefix) else ""
            new = mapping.get(key(v[len(pre):]))
            if new:
                changed += 1
                return pre + new
            return v
        df["image_name"] = df["image_name"].map(fix)
        if changed:
            shutil.copy(p, p + ".bak")
            df.to_csv(p, index=False, encoding="utf-8")
            print(f"updated {changed} rows in {p} (backup: {os.path.basename(p)}.bak)")
    print("Done. Restart the website and refresh.")


if __name__ == "__main__":
    main()