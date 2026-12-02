

import argparse
import os
import re
import sys
import time

import pandas as pd
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(PROJECT_ROOT, "data", "raw")

DATASETS = {
    "english": {
        "csv": os.path.join(RAW, "english_meme_labels.csv"),
        "images": os.path.join(RAW, "english_meme", "images"),
        "rel_prefix": "english_meme/images",
        "sentiment_model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    },
    "hindi_hinglish": {
        "csv": os.path.join(RAW, "hindi_hinglish_meme_labels.csv"),
        "images": os.path.join(RAW, "hindi_hinglish_meme"),
        "rel_prefix": "hindi_hinglish_meme",
        "sentiment_model": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    },
}
COMBINED_CSV = os.path.join(RAW, "combined_labels.csv")
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}

LOW_SENT_CONF = 0.60
LOW_OCR_CONF = 0.50

COLUMNS = ["image_name", "text_corrected", "overall_sentiment", "language", "confidence",
           "ocr_conf", "offensive", "label_source", "status", "needs_review", "review_reason",
           "ocr_engine", "sent_model", "ai_text", "ai_sentiment", "text_human", "human_label"]

# ----------------------------------------------------------------------------- text helpers
WATERMARK = re.compile(
    r"(?i)\b(?:rvcjinsta|rvcj|imgflip(?:\.com)?|memegenerator(?:\.net)?|quickmeme(?:\.com)?|"
    r"memecenter(?:\.com)?|makeameme(?:\.org)?|9gag(?:\.com)?|reddit\.com|theindianmeme|"
    r"sarcastic_us|troll_cricket|ifunny(?:\.co)?|cheezburger(?:\.com)?)\b[\w\.-]*")
JUNK = re.compile(r"[~|\\/_^{}*+=<>]+")

HINGLISH_WORDS = set("""hai hain nahi nahin nhi kya kyun kyu kaise kaisa kaun kab kahan ye yeh woh wo
mera meri mere tera teri tere tumhara hum tum aap main mai mujhe tujhe usko isko apna apni
bhai yaar bhaiya dost beta aur ya toh to bhi sirf bahut bohot ekdum bas abhi phir fir
kar karo karna karenge kiya kiye gaya gayi gaye raha rahi rahe tha thi the hoga hogi
chal chalo chalte ja jao jana aaya aaye aana de do dena le lo lena bol bolo kehna
accha acha achha theek thik sahi galat mast zabardast jaldi dekho dekh samajh
paas saath liye ke ki ka ko se mein pe par sab kuch koi kisi""".split())

ABUSE = re.compile(
    r"(?i)(?<![a-z])(?:chutiy\w*|madarchod\w*|maadarchod\w*|behenchod\w*|bhenchod\w*|bhosd\w*|"
    r"gandu\w*|gaandu\w*|gaand\w*|lund\w*|randi\w*|harami\w*|haramzad\w*|kamin[ae]\w*|kutt[ae]\w*|"
    r"saala|bsdk|mc|bc|"
    r"fuck\w*|shit\w*|bitch\w*|asshole\w*|bastard\w*|dick\w*|slut\w*|whore\w*|"
    r"maa\s*(?:ki\s*)?(?:chod|chud|ka)\w*|teri\s*maa\w*)(?![a-z])"
    r"|चूतिया|चुतिया|मादरचोद|बहनचोद|भोसड़ी|गांडू|गांड|लंड|रंडी|हरामी|हरामज़ादा|कमीना|कुत्ता|कुत्ते|साला|माँ\s*की|मां\s*की")


def clean_text(text):
    text = WATERMARK.sub(" ", text or "")
    text = JUNK.sub(" ", text)
    return " ".join(text.split())


def detect_language(text):
    """english / hindi (Devanagari) / hinglish (romanized Hindi) / none"""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "none"
    deva = sum("\u0900" <= c <= "\u097F" for c in letters)
    if deva / len(letters) >= 0.3:
        return "hindi"
    words = re.findall(r"[a-z]+", text.lower())
    if not words:
        return "other"
    hits = sum(w in HINGLISH_WORDS for w in words)
    # "to", "ke", "se" ... are also English words, so require real Hinglish evidence
    strong = sum(w in HINGLISH_WORDS and w not in {"to", "do", "de", "me", "an", "so", "ya", "ke", "ki", "ka", "ko", "se", "le", "pe", "par", "bas", "ja", "the", "tha"} for w in words)
    return "hinglish" if (strong >= 2 or (hits / len(words) >= 0.3 and strong >= 1)) else "english"


def norm_label(x):
    s = str(x).strip().lower()
    if s in ("", "nan", "none"):
        return ""
    if "pos" in s:
        return "positive"
    if "neg" in s:
        return "negative"
    if "neu" in s:
        return "neutral"
    return ""


# ----------------------------------------------------------------------------- OCR
def order_boxes(items):
    """items: (cx, cy, h, text). Group into lines by y, then left-to-right inside a line."""
    if not items:
        return []
    items = sorted(items, key=lambda t: t[1])
    med_h = sorted(t[2] for t in items)[len(items) // 2] or 1
    lines, cur, cur_y = [], [items[0]], items[0][1]
    for it in items[1:]:
        if abs(it[1] - cur_y) <= 0.6 * med_h:
            cur.append(it)
            cur_y = sum(t[1] for t in cur) / len(cur)
        else:
            lines.append(cur); cur, cur_y = [it], it[1]
    lines.append(cur)
    return [" ".join(t[3] for t in sorted(line, key=lambda t: t[0])) for line in lines]


class EasyOCREngine:
    name = "easyocr"

    def __init__(self, gpu=False, fast=False):
        import easyocr
        self.fast = fast
        print("Loading EasyOCR (Hindi + English) ...")
        self.reader = easyocr.Reader(["hi", "en"], gpu=gpu, verbose=False)

    @staticmethod
    def _variants(im):
        """Several versions of the same meme; the one that gives the most confident text wins."""
        from PIL import ImageEnhance, ImageFilter, ImageOps
        w, h = im.size
        s = 1280.0 / max(w, h)                       # bring every meme to ~1280px on the long side
        big = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.LANCZOS)
        gray = ImageOps.autocontrast(ImageOps.grayscale(big), cutoff=2)
        sharp = ImageEnhance.Contrast(big).enhance(1.6).filter(ImageFilter.UnsharpMask(2, 150, 3))
        return [("scaled", big), ("gray", gray.convert("RGB")), ("sharp", sharp)]

    def _run(self, img):
        import numpy as np
        items, confs = [], []
        res = self.reader.readtext(np.array(img), detail=1, paragraph=False,
                                   text_threshold=0.5, low_text=0.3, link_threshold=0.4,
                                   contrast_ths=0.1, adjust_contrast=0.7, mag_ratio=1.0,
                                   width_ths=0.7, decoder="greedy")
        for box, txt, conf in res:
            txt = str(txt).strip()
            if not txt or conf < 0.15:
                continue
            ys = [p[1] for p in box]; xs = [p[0] for p in box]
            items.append(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(ys) - min(ys), txt))
            confs.append(float(conf))
        text = clean_text(" ".join(order_boxes(items)))
        mean = sum(confs) / len(confs) if confs else 0.0
        return text, mean, sum(c * len(t[3]) for c, t in zip(confs, items))   # score = confident characters

    def read(self, path):
        with Image.open(path) as im:
            im = im.convert("RGB")
            best = ("", 0.0, -1.0)
            variants = self._variants(im)
            if self.fast:                            # CPU-friendly: only the first version
                variants = variants[:1]
            for _, img in variants:
                r = self._run(img)
                if r[2] > best[2]:
                    best = r
        return best[0], best[1]


class TesseractEngine:
    name = "tesseract"

    def __init__(self, langs="eng", tessdata_dir=""):
        import pytesseract
        self.pt, self.langs = pytesseract, langs
        win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.name == "nt" and os.path.exists(win):
            pytesseract.pytesseract.tesseract_cmd = win
        self.cfg = "--psm 11" + (f' --tessdata-dir "{os.path.abspath(tessdata_dir)}"' if tessdata_dir else "")

    def read(self, path):
        with Image.open(path) as im:
            im = im.convert("RGB")
            if max(im.size) < 800:
                s = 1000.0 / max(im.size)
                im = im.resize((int(im.width * s), int(im.height * s)), Image.Resampling.LANCZOS)
            d = self.pt.image_to_data(im, lang=self.langs, config=self.cfg, output_type=self.pt.Output.DICT)
        words, confs = [], []
        for t, c in zip(d["text"], d["conf"]):
            try:
                c = float(c)
            except Exception:
                continue
            if t.strip() and c >= 20:
                words.append(t.strip()); confs.append(c / 100.0)
        return clean_text(" ".join(words)), (sum(confs) / len(confs) if confs else 0.0)


# ----------------------------------------------------------------------------- sentiment
class Sentiment:
    def __init__(self, model_name, batch=16):
        from transformers import pipeline
        import torch
        print(f"Loading sentiment model {model_name} ...")
        self.name, self.batch = model_name, batch
        self.pipe = pipeline("text-classification", model=model_name, top_k=None, truncation=True,
                             max_length=128, device=0 if torch.cuda.is_available() else -1)
        id2label = getattr(self.pipe.model.config, "id2label", {}) or {}
        self.map = {}
        for i, lab in id2label.items():
            n = norm_label(lab)
            if not n:                                 # LABEL_0 / LABEL_1 / LABEL_2
                n = ["negative", "neutral", "positive"][int(i)] if int(i) < 3 else ""
                print(f"  WARNING: label '{lab}' assumed to be '{n}' - check the model card.")
            self.map[str(lab)] = n

    def predict(self, texts):
        out = []
        for i in range(0, len(texts), self.batch):
            for res in self.pipe(texts[i:i + self.batch]):
                probs = {"negative": 0.0, "neutral": 0.0, "positive": 0.0}
                for r in res:
                    n = self.map.get(str(r["label"]), norm_label(r["label"]))
                    if n:
                        probs[n] += float(r["score"])
                lab = max(probs, key=probs.get)
                out.append((lab, probs[lab], probs))
        return out



# ----------------------------------------------------------------------------- rule layer (Hinglish aware)
# Sentiment models are trained on English tweets and often call a Hinglish insult "neutral".
# So the final label = model probabilities + a word-list score for insults / praise.
STRONG_NEG = re.compile(
    r"(?i)(?<![a-z])(?:chutiy\w*|madarchod\w*|maadarchod\w*|behenchod\w*|bhenchod\w*|bhosd\w*|gandu\w*|"
    r"gaandu\w*|lund\w*|randi\w*|harami\w*|haramzad\w*|kamin[ae]\w*|bsdk|mc|bc|"
    r"fuck\w*|shit\w*|bitch\w*|asshole\w*|bastard\w*|slut\w*|whore\w*|moron\w*|"
    r"maa\s*(?:ki\s*)?(?:chod|chud)\w*|teri\s*maa\w*|"
    r"nalayak\w*|badtameez\w*|besharam\w*|ghatiya\w*|bakwas\w*|bekaar|bekar|nikamm?[ae]\w*|"
    r"jahil\w*|bewakoof\w*|bevakoof\w*|pagal\w*|ullu|gadha|gadhe|kutt[ae]\w*|suar|"
    r"idiot\w*|stupid\w*|loser\w*|useless|worthless|trash|garbage|pathetic|disgusting|hate\w*|"
    r"worst|terrible|horrible|dhokha\w*|jhoot\w*|nafrat|lanat|sharm\s*karo|dafa\s*ho|"
    r"die|kill|shut\s*up|get\s*lost|chup\s*kar\w*|bhaad\s*mein|bhad\s*me\w*)(?![a-z])"
    r"|चूतिया|चुतिया|मादरचोद|बहनचोद|भोसड़ी|गांडू|गांड|लंड|रंडी|हरामी|हरामज़ादा|हरामखोर|कमीना|कमीने|"
    r"कुत्ता|कुत्ते|बेवकूफ|बेवक़ूफ़|पागल|गधा|गधे|उल्लू|नालायक|बकवास|घटिया|निकम्मा|बेशर्म|बदतमीज़?|"
    r"नफरत|लानत|धोखा|झूठा|झूठ|शर्म\s*करो|चुप\s*कर|भाड़\s*में")
STRONG_POS = re.compile(
    r"(?i)(?<![a-z])(?:mast|badhiya|badiya|zabardast|jabardast|shandar|shaandar|kamaal|lajawab|behtareen|"
    r"pyaar|pyar|love\w*|great|awesome|amazing|excellent|fantastic|wonderful|brilliant|superb|best|"
    r"congrat\w*|badhai|mubarak|shukriya|dhanyavaad|thank\w*|khush\w*|happy|enjoy\w*|maza|majedar|"
    r"proud|beautiful|sundar|shabash|wah|waah|jeet|jeeto|winner|smile|hasna|hasi|"
    r"sabse\s*acha|sabse\s*achha|bahut\s*acha|bahut\s*achha|bahut\s*badhiya|best\s*friend)(?![a-z])"
    r"|बढ़िया|बढ़ियाँ|ज़बरदस्त|जबरदस्त|शानदार|कमाल|लाजवाब|बेहतरीन|प्यार|मुबारक|बधाई|शुक्रिया|धन्यवाद|"
    r"खुश|मज़ा|मजा|मज़ेदार|मजेदार|सुंदर|शाबाश|वाह|जीत")
NEGATION = re.compile(r"(?i)(?<![a-z])(?:not|no|never|nahi|nahin|nhi|na|mat|without)(?![a-z])|नहीं|मत|ना\b")


def refine(text, probs):
    """Combine model probabilities with the word lists. Returns (label, confidence, note)."""
    neg_hits = [m.group(0) for m in STRONG_NEG.finditer(text)]
    pos_hits = []
    for m in STRONG_POS.finditer(text):
        around = text[max(0, m.start() - 14):m.start()] + " " + text[m.end():m.end() + 14]
        if NEGATION.search(around):               # "acha nahi" style negation: count it as negative
            neg_hits.append("not " + m.group(0))
        else:
            pos_hits.append(m.group(0))
    model_lab = max(probs, key=probs.get)
    score = probs["positive"] - probs["negative"]             # -1 .. +1
    score += 0.45 * min(len(pos_hits), 3) - 0.55 * min(len(neg_hits), 3)
    # the model's "neutral" is weak evidence for Hinglish: only keep it if the score is really near 0
    if score >= 0.30:
        lab = "positive"
    elif score <= -0.30:
        lab = "negative"
    else:
        lab = "neutral"
    if ABUSE.search(text) and lab != "negative" and not pos_hits:
        lab = "negative"                                       # abusive words, nothing positive -> negative
    conf = min(0.99, 0.5 + abs(score) / 2)
    note = ""
    if lab != model_lab:
        note = f"rule:{model_lab}->{lab}"
    return lab, conf, note


# ----------------------------------------------------------------------------- csv logic
def load_frame(ds):
    cfg = DATASETS[ds]
    folder = cfg["images"]
    if not os.path.isdir(folder):
        sys.exit(f"Image folder not found: {folder}")
    files = sorted((f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in IMG_EXT),
                   key=lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)])
    if os.path.exists(cfg["csv"]):
        df = pd.read_csv(cfg["csv"], dtype=str, keep_default_na=False)
    else:
        df = pd.DataFrame(columns=["image_name"])
    df["image_name"] = df["image_name"].astype(str).str.strip()
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = ""
    # CSVs from older scripts: keep their text / label as the starting point
    m = df["ai_text"] == ""
    df.loc[m, "ai_text"] = df.loc[m, "text_corrected"]
    m = df["ai_sentiment"] == ""
    df.loc[m, "ai_sentiment"] = df.loc[m, "overall_sentiment"]
    have = set(df["image_name"])
    missing = [f for f in files if f not in have]
    if missing:
        print(f"{len(missing)} images in the folder were not in the CSV - adding them")
        df = pd.concat([df, pd.DataFrame({"image_name": missing})], ignore_index=True).fillna("")
    gone = (~df["image_name"].isin(set(files))).sum()
    if gone:
        print(f"Note: {gone} CSV rows have no image file in {folder}; kept but skipped.")
    return df[COLUMNS + [c for c in df.columns if c not in COLUMNS]].fillna("")


def apply_human(df):
    h = df["human_label"].map(norm_label)
    has_h = h != ""
    df.loc[has_h, "overall_sentiment"] = h[has_h]
    df.loc[has_h, "label_source"] = "human"
    t = df["text_human"].astype(str).str.strip()
    has_t = t != ""
    df.loc[has_t, "text_corrected"] = t[has_t]
    auto = (~has_h) & (df["status"] == "ok")
    df.loc[auto, "overall_sentiment"] = df.loc[auto, "ai_sentiment"]
    df.loc[auto, "label_source"] = "model"

    reasons = []
    for _, r in df.iterrows():
        rs = []
        if r["human_label"].strip() == "" and r["status"] != "":
            if r["status"] == "no_text":
                rs.append("no_text")
            if r["status"] == "ok":
                conf = pd.to_numeric(r["confidence"], errors="coerce")
                oc = pd.to_numeric(r["ocr_conf"], errors="coerce")
                if pd.notna(conf) and conf < LOW_SENT_CONF:
                    rs.append("low_sentiment_conf")
                if pd.notna(oc) and oc < LOW_OCR_CONF and r["text_human"].strip() == "":
                    rs.append("low_ocr_conf")
                if r["offensive"] == "True" and r["overall_sentiment"] != "negative":
                    rs.append("abusive_but_not_negative")
                if len(r["text_corrected"].strip()) < 4:
                    rs.append("very_short_text")
        reasons.append(";".join(rs))
    df["review_reason"] = reasons
    df["needs_review"] = (df["review_reason"] != "").map({True: "True", False: "False"})
    return df


def save(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)


def rebuild_combined():
    parts = []
    for ds, cfg in DATASETS.items():
        if not os.path.exists(cfg["csv"]):
            continue
        d = pd.read_csv(cfg["csv"], dtype=str, keep_default_na=False)
        if "overall_sentiment" not in d.columns:
            continue
        d["overall_sentiment"] = d["overall_sentiment"].map(norm_label)
        src = d["label_source"] if "label_source" in d.columns else pd.Series([""] * len(d), index=d.index)
        has_text = d["text_corrected"].astype(str).str.strip() != ""
        d = d[(d["overall_sentiment"] != "") & (has_text | (src == "human"))]
        d = d[d["image_name"].map(lambda n: os.path.exists(os.path.join(cfg["images"], n)))]
        parts.append(pd.DataFrame({
            "image_name": cfg["rel_prefix"] + "/" + d["image_name"],
            "text_corrected": d["text_corrected"],
            "overall_sentiment": d["overall_sentiment"],
            "lang": ds,
            "label_source": src.loc[d.index].replace("", "legacy"),
        }))
    if not parts:
        return
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(COMBINED_CSV, index=False, encoding="utf-8")
    print(f"\nWrote {COMBINED_CSV}: {len(out)} rows")
    print(out.groupby(["lang", "overall_sentiment"]).size().unstack(fill_value=0).to_string())
    print(out.groupby(["lang", "label_source"]).size().unstack(fill_value=0).to_string())


def summary(df):
    print(f"\n  rows: {len(df)} | labeled by model: {(df['label_source'] == 'model').sum()} | "
          f"human-corrected: {(df['label_source'] == 'human').sum()} | "
          f"no text found: {(df['status'] == 'no_text').sum()} | "
          f"not processed yet: {(df['status'] == '').sum()}")
    ok = df[df["status"] == "ok"]
    if len(ok):
        print("  sentiment:", ok["overall_sentiment"].value_counts().to_dict())
        print("  language :", ok["language"].value_counts().to_dict())
    print(f"  needs_review: {(df['needs_review'] == 'True').sum()}  "
          f"(edit `human_label` / `text_human` for these, then run with --no_label)")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Local OCR + sentiment labeling for memes")
    ap.add_argument("--dataset", choices=list(DATASETS), default="hindi_hinglish")
    ap.add_argument("--images", default="", help="override the image folder")
    ap.add_argument("--limit", type=int, default=0, help="process at most N images this run")
    ap.add_argument("--ocr", choices=["easyocr", "tesseract"], default="easyocr")
    ap.add_argument("--langs", default="eng+hin", help="tesseract languages")
    ap.add_argument("--tessdata_dir", default="")
    ap.add_argument("--sentiment_model", default="", help="Hugging Face sentiment model id")
    ap.add_argument("--redo_ocr", action="store_true", help="re-read the text of every image")
    ap.add_argument("--relabel", action="store_true", help="re-predict sentiment for every row")
    ap.add_argument("--no_label", action="store_true", help="only apply your edits + rebuild combined CSV")
    ap.add_argument("--gpu", action="store_true", help="use GPU for EasyOCR")
    ap.add_argument("--fast", action="store_true", help="CPU-friendly: one OCR pass per image (about 3x faster)")
    args = ap.parse_args()

    if args.images:
        DATASETS[args.dataset]["images"] = args.images
    cfg = DATASETS[args.dataset]
    df = load_frame(args.dataset)

    if not args.no_label:
        # ---------------- phase 1: OCR ----------------
        eng_name = args.ocr
        need_ocr = []
        for i, r in df.iterrows():
            if not os.path.exists(os.path.join(cfg["images"], r["image_name"])):
                continue
            if r["text_human"].strip():
                continue
            if args.redo_ocr:
                if r["ocr_engine"] != eng_name:
                    need_ocr.append(i)
            elif r["text_corrected"].strip() == "" and r["status"] != "no_text":
                need_ocr.append(i)
        if args.limit:
            need_ocr = need_ocr[:args.limit]
        if need_ocr:
            print(f"OCR ({eng_name}) on {len(need_ocr)} images ...")
            ocr = (EasyOCREngine(gpu=args.gpu, fast=args.fast) if eng_name == "easyocr"
                   else TesseractEngine(args.langs, args.tessdata_dir))
            t0 = time.time()
            for n, i in enumerate(need_ocr, 1):
                path = os.path.join(cfg["images"], df.at[i, "image_name"])
                try:
                    text, conf = ocr.read(path)
                except Exception as e:
                    text, conf = "", 0.0
                    if n == 1:
                        print(f"  OCR problem on first image: {e}")
                df.at[i, "ai_text"] = text
                df.at[i, "text_corrected"] = text
                df.at[i, "ocr_conf"] = f"{conf:.2f}"
                df.at[i, "ocr_engine"] = eng_name
                df.at[i, "status"] = "ocr_done" if text else "no_text"
                df.at[i, "ai_sentiment"] = "" if not text else df.at[i, "ai_sentiment"]
                print(f"  [{n}/{len(need_ocr)}] {time.time() - t0:.0f}s  {df.at[i, 'image_name']}: {text[:60]}", flush=True)
                if n % 10 == 0 or n == len(need_ocr):
                    df = apply_human(df); save(df, cfg["csv"])

        # ---------------- phase 2: language + sentiment ----------------
        model_name = args.sentiment_model or cfg["sentiment_model"]
        todo = []
        for i, r in df.iterrows():
            text = r["text_corrected"].strip()
            if not text or r["human_label"].strip() and not args.relabel:
                continue
            if not os.path.exists(os.path.join(cfg["images"], r["image_name"])):
                continue
            if args.relabel or r["status"] != "ok" or r["sent_model"] != model_name:
                todo.append(i)
        if args.limit and not need_ocr:
            todo = todo[:args.limit]
        if todo:
            print(f"Sentiment ({model_name}) on {len(todo)} rows ...")
            sent = Sentiment(model_name)
            texts = [df.at[i, "text_corrected"][:512] for i in todo]
            preds = sent.predict(texts)
            for i, t, (mlab, mconf, probs) in zip(todo, texts, preds):
                lab, conf, note = refine(t, probs)
                df.at[i, "ai_sentiment"] = lab
                df.at[i, "confidence"] = f"{conf:.2f}"
                df.at[i, "language"] = detect_language(t)
                df.at[i, "offensive"] = str(bool(ABUSE.search(t)))
                df.at[i, "sent_model"] = model_name
                df.at[i, "status"] = "ok"
        # language for rows without text
        nt = df["status"] == "no_text"
        df.loc[nt, "language"] = "none"

    df = apply_human(df)
    save(df, cfg["csv"])
    print(f"\nSaved {cfg['csv']}")
    summary(df)
    rebuild_combined()


if __name__ == "__main__":
    main()