

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MOJIBAKE = re.compile(r"[\u0080-ÿ�]+")      # broken emoji such as "ð¯" in the Excel files


def clean(s):
    s = MOJIBAKE.sub(" ", str(s))
    return re.sub(r"\s+", " ", s).strip()


def read(path):
    df = pd.read_excel(path, dtype=str, keep_default_na=False)
    low = {c.lower().strip(): c for c in df.columns}
    t = low.get("title_hindi") or low.get("title")
    x = low.get("content_hindi") or low.get("content") or low.get("text")
    r = low.get("rating")
    lb = low.get("labels") or low.get("label")
    if not (x and (r or lb)):
        raise SystemExit(f"{path}: expected columns title_hindi, content_hindi, rating, labels - found {list(df.columns)}")
    out = pd.DataFrame({"title": df[t] if t else "", "text": df[x], "rating": df[r] if r else "",
                        "label": df[lb] if lb else ""})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="data/raw/review_text_hindi.csv")
    a = ap.parse_args()

    df = pd.concat([read(a.train), read(a.test)], ignore_index=True)
    for c in ("title", "text"):
        df[c] = df[c].map(clean)
    df["label"] = df["label"].str.strip().str.lower()
    miss = ~df["label"].isin(["negative", "neutral", "positive"])
    if miss.any():                                           # fall back to the star rating
        r = pd.to_numeric(df["rating"], errors="coerce")
        df.loc[miss, "label"] = r[miss].map({1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"})
    df = df[df["label"].notna() & (df["text"].str.len() > 3)]
    before = len(df)
    df = df.drop_duplicates(subset=["title", "text"]).drop_duplicates(subset=["text", "label"])
    print(f"{before} rows -> {len(df)} after removing duplicates (train and test shared some reviews)")
    print(df["label"].value_counts().to_dict())

    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    df[["label", "title", "text", "rating"]].to_csv(out, index=False, encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
