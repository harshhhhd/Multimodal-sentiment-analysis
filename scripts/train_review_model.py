

import argparse

from src.review_model import LANGS, train

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="all", choices=["all", "en", "hi", "hl"])
    ap.add_argument("--csv", default="", help="path to the CSV (only with --lang en or hi)")
    ap.add_argument("--max_rows", type=int, default=0,
                    help="read at most N rows (0 = all). English default is 300000.")
    ap.add_argument("--test_size", type=float, default=0.1)
    ap.add_argument("--C", type=float, default=4.0, help="regularisation strength (higher = fits more)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    langs = list(LANGS) if a.lang == "all" else [a.lang]
    for lg in langs:
        rows = a.max_rows if a.max_rows else (300000 if lg == "en" else 0)
        try:
            print(f"\n=== {LANGS[lg]['name']} ===")
            train(a.csv or None, rows, a.test_size, a.seed, a.C, lang=lg)
        except FileNotFoundError as e:
            if a.lang == "all":
                print(f"skipped: {e}")
            else:
                raise
