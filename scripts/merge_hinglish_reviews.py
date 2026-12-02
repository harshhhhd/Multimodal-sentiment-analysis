

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEXT_NAMES = ["text", "review", "review_text", "content", "sentence", "comment", "tweet", "body", "hinglish", "text_hinglish", "content_hinglish"]
TITLE_NAMES = ["title", "summary", "headline", "title_hinglish"]
LABEL_NAMES = ["label", "labels", "sentiment", "polarity", "rating", "stars", "star", "score", "class", "sentiment_label"]
DEVA = re.compile(r"[ऀ-ॿ]")
MOJIBAKE = re.compile(r"[\u0080-ÿ�]+")


def read_any(path):
    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p, dtype=str, keep_default_na=False)
    return pd.read_csv(p, dtype=str, keep_default_na=False, sep="\t" if p.suffix.lower() == ".tsv" else ",",
                       encoding="utf-8", encoding_errors="replace", on_bad_lines="skip")


def pick(df, names, explicit=""):
    if explicit:
        if explicit not in df.columns:
            raise SystemExit(f"Column '{explicit}' not found. Columns: {list(df.columns)}")
        return explicit
    low = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    return None


def parse_map(text):
    m = {}
    for part in text.split(","):
        k, _, v = part.partition("=")
        m[k.strip().lower()] = v.strip().lower()
    return m


def map_labels(series, label_map):
    s = series.astype(str).str.strip().str.strip('"').str.lower()
    if label_map:
        return s.map(label_map)
    words = s.map(lambda v: "positive" if v.startswith("pos") else "negative" if v.startswith("neg")
                  else "neutral" if v.startswith(("neu", "mix")) else None)
    if words.notna().mean() > 0.9:
        return words
    n = pd.to_numeric(s, errors="coerce")
    vals = set(n.dropna().astype(int).unique())
    if vals and vals <= {1, 2, 3, 4, 5} and len(vals) > 2:
        return n.map({1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"})
    if vals and vals <= {0, 1}:
        return n.map({0: "negative", 1: "positive"})
    raise SystemExit(
        f"Cannot tell what the label values {[int(v) for v in sorted(vals)][:8] or sorted(set(s))[:8]} mean.\n"
        'Pass --label_map, for example:  --label_map "0=negative,1=neutral,2=positive"')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--out", default="data/raw/review_text_hinglish.csv")
    ap.add_argument("--text_col", default="")
    ap.add_argument("--title_col", default="")
    ap.add_argument("--label_col", default="")
    ap.add_argument("--label_map", default="", help='e.g. "0=negative,1=neutral,2=positive"')
    ap.add_argument("--keep_devanagari", action="store_true",
                    help="keep rows written in Devanagari (default: drop them, they belong in the Hindi tab)")
    a = ap.parse_args()

    frames = []
    for f in a.input:
        df = read_any(f)
        tc, lc = pick(df, TEXT_NAMES, a.text_col), pick(df, LABEL_NAMES, a.label_col)
        if tc is None or lc is None:
            raise SystemExit(
                f"{f}: this file has no sentiment label / rating column (columns: {list(df.columns)}).\n"
                "The review model learns from labelled examples, so it needs a column such as "
                "'label', 'sentiment' or 'rating' next to the review text.\n"
                "(A chat / instruction dataset with user_message + assistant_response cannot be used.)")
        t = pick(df, TITLE_NAMES, a.title_col)
        out = pd.DataFrame({"title": df[t] if t else "", "text": df[tc], "raw": df[lc]})
        out["label"] = map_labels(df[lc], parse_map(a.label_map) if a.label_map else None)
        out["rating"] = df[lc].where(pd.to_numeric(df[lc], errors="coerce").notna(), "")
        print(f"{f}: {len(out)} rows | text='{tc}' label='{lc}'")
        frames.append(out)

    df = pd.concat(frames, ignore_index=True)
    for c in ("title", "text"):
        df[c] = df[c].map(lambda x: re.sub(r"\s+", " ", MOJIBAKE.sub(" ", str(x))).strip())
    df = df[df["label"].isin(["negative", "neutral", "positive"]) & (df["text"].str.len() > 3)]
    if not a.keep_devanagari:
        n0 = len(df)
        df = df[~df["text"].map(lambda x: len(DEVA.findall(x)) > 0.3 * max(1, len(x)))]
        if n0 - len(df):
            print(f"dropped {n0 - len(df)} Devanagari rows (use --keep_devanagari to keep them)")
    n0 = len(df)
    df = df.drop_duplicates(subset=["title", "text"]).drop_duplicates(subset=["text", "label"])
    print(f"{n0} rows -> {len(df)} after removing duplicates")
    counts = df["label"].value_counts().to_dict()
    print("classes:", counts)
    if len(counts) < 2:
        raise SystemExit("Need at least two sentiment classes.")

    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    df[["label", "title", "text", "rating"]].to_csv(out, index=False, encoding="utf-8")
    print(f"Saved {out}\nNext:  python -m scripts.train_review_model --lang hl")


if __name__ == "__main__":
    main()
