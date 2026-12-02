

import os
import re
import unicodedata
from dataclasses import dataclass

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# EasyOCR language sets per dataset. 'hi' can only be combined with 'en'.
LANG_SETS = {
    "english": [("en",)],
    "hindi_hinglish": [("en",), ("hi", "en")],
}

_READERS = {}


def _get_reader(langs):
    if langs not in _READERS:
        import easyocr
        try:
            import torch
            gpu = torch.cuda.is_available()
        except Exception:
            gpu = False
        _READERS[langs] = easyocr.Reader(list(langs), gpu=gpu, verbose=False)
    return _READERS[langs]


# --------------------------------------------------------------------------- image helpers
def read_image(path):
    """Read an image (works with non-ASCII Windows paths). Returns BGR array or None."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is not None:
            return img
    except Exception:
        pass
    try:
        from PIL import Image
        with Image.open(path) as im:
            return cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _resize(img, target=1600):
    h, w = img.shape[:2]
    m = max(h, w)
    if m < target:
        s = min(3.0, target / m)
        return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    if m > 2600:
        s = 2600 / m
        return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def make_variants(img, fast=False):
    img = _resize(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    variants = [("orig", img), ("clahe", clahe)]
    if not fast:
        # classic meme font: white letters with dark outline -> black text on white
        mask = (gray > 205).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        variants.append(("white_text", 255 - mask))
        variants.append(("inverted", 255 - gray))
    return variants


# --------------------------------------------------------------------------- text assembly
def _assemble(items, min_conf):
    """EasyOCR detections -> (text in reading order, mean confidence)."""
    boxes = []
    for box, txt, conf in items:
        txt = (txt or "").strip()
        if not txt or conf < min_conf:
            continue
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        boxes.append({"t": txt, "c": float(conf), "x": min(xs),
                      "yc": (min(ys) + max(ys)) / 2, "h": max(ys) - min(ys)})
    if not boxes:
        return "", 0.0
    boxes.sort(key=lambda b: b["yc"])
    med_h = float(np.median([b["h"] for b in boxes])) or 1.0
    lines = []
    for b in boxes:
        if lines and abs(b["yc"] - lines[-1]["yc"]) <= 0.6 * med_h:
            lines[-1]["items"].append(b)
            lines[-1]["yc"] = float(np.mean([i["yc"] for i in lines[-1]["items"]]))
        else:
            lines.append({"yc": b["yc"], "items": [b]})
    text = " ".join(" ".join(i["t"] for i in sorted(l["items"], key=lambda i: i["x"])) for l in lines)
    conf = float(np.average([b["c"] for b in boxes], weights=[len(b["t"]) for b in boxes]))
    return text, conf


# --------------------------------------------------------------------------- cleaning
_URL = re.compile(r"(https?:\S+|www\.\S+|\b\S+\.(?:com|co|org|net|in|io)\b\S*)", re.I)
_WATERMARK = re.compile(
    r"\b(?:imgflip|memegenerator|quickmeme|memecenter|makeameme|9gag|ifunny|cheezburger|"
    r"memedroid|imgur|rvcjinsta|rvcj)\b[\w.\-]*", re.I)
_HANDLE = re.compile(r"(?<!\w)@\w+")
_DEBRIS = re.compile(r"[~|\\^_{}<>=*+\[\]`¬¦]+")
_LONE_SYMBOL = re.compile(r"(?<!\S)[^\w\s?!.\u0900-\u097F]+(?!\S)")


def clean_text(text):
    """Remove watermarks/URLs/handles/OCR debris. Real words are never deleted or 'fixed'."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    text = _URL.sub(" ", text)
    text = _WATERMARK.sub(" ", text)
    text = _HANDLE.sub(" ", text)
    text = _DEBRIS.sub(" ", text)
    text = _LONE_SYMBOL.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"^[\s\-:;.,]+|[\s\-:;,]+$", "", text)


# --------------------------------------------------------------------------- quality scoring
_LATIN_NUM = re.compile(r"^\d+(st|nd|rd|th|k|s|%)?$", re.I)


def _token_ok(tok):
    t = tok.strip(".,!?:;\"'()-–—#")
    if not t:
        return True
    if any("\u0900" <= c <= "\u097F" for c in t):          # Devanagari word: must be pure Devanagari
        return all("\u0900" <= c <= "\u097F" or c in "-'" for c in t)
    if t.isdigit() or _LATIN_NUM.match(t):
        return True
    if not re.fullmatch(r"[A-Za-z][A-Za-z'\-]*", t):        # digits/symbols glued to letters
        return False
    if len(t) <= 2:
        return True
    if re.search(r"(.)\1\1", t) or re.fullmatch(r"[Il]{3,}", t):
        return False
    if t.isupper() and len(t) <= 4:                          # short acronyms: RCB, KBC, PUBG
        return True
    if re.search(r"[^aeiouyAEIOUY]{5,}", t):                 # 5+ consonants in a row is not a word
        return False
    if re.search(r"[a-z][A-Z]", t):                          # mid-word case flip: UlaplE
        return False
    vowels = sum(c in "aeiouyAEIOUY" for c in t)
    if vowels == 0:
        return False
    if len(t) >= 5 and not (0.18 <= vowels / len(t) <= 0.75):
        return False
    return True


def quality(text, conf):
    """0..1 score: how much the text looks like real words (not OCR noise)."""
    if not text or not text.strip():
        return 0.0
    chars = [c for c in text if not c.isspace()]
    good = sum(unicodedata.category(c)[0] in "LMN" or c in ".,!?'\"-:()" for c in chars)
    alpha = good / len(chars)
    toks = text.split()
    ok = sum(_token_ok(t) for t in toks) / len(toks)
    size = min(1.0, len(toks) / 4)
    return round((0.3 * min(conf, 1.0) + 0.7 * ok) * alpha * (0.6 + 0.4 * size), 4)


# --------------------------------------------------------------------------- engine
@dataclass
class OCRResult:
    text: str
    quality: float
    engine: str


class OCREngine:
    def __init__(self, dataset="hindi_hinglish", fast=False, tessdata_dir="",
                 min_conf=0.25, good_enough=0.85):
        self.lang_sets = LANG_SETS.get(dataset, LANG_SETS["hindi_hinglish"])
        self.fast = fast
        self.tessdata_dir = tessdata_dir
        self.min_conf = min_conf
        self.good_enough = good_enough
        self.tess_langs = "eng" if dataset == "english" else "eng+hin"
        self.use_tess = False
        try:
            import pytesseract
            win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            if os.name == "nt" and os.path.exists(win):
                pytesseract.pytesseract.tesseract_cmd = win
            pytesseract.get_tesseract_version()
            self.use_tess = True
        except Exception:
            pass

    def _tess_read(self, gray):
        import pytesseract
        cfg = "--psm 6"
        if self.tessdata_dir:
            cfg += f' --tessdata-dir "{os.path.abspath(self.tessdata_dir)}"'
        d = pytesseract.image_to_data(gray, lang=self.tess_langs, config=cfg,
                                      output_type=pytesseract.Output.DICT)
        lines = {}
        for i, t in enumerate(d["text"]):
            t = (t or "").strip()
            try:
                c = float(d["conf"][i])
            except (TypeError, ValueError):
                c = -1.0
            if not t or c < 30:
                continue
            key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            lines.setdefault(key, []).append((d["left"][i], t, c))
        text = " ".join(" ".join(w for _, w, _ in sorted(ws)) for _, ws in sorted(lines.items()))
        confs = [c for ws in lines.values() for _, _, c in ws]
        return text, (sum(confs) / len(confs) / 100.0 if confs else 0.0)

    def extract(self, path):
        img = read_image(path)
        if img is None:
            return OCRResult("", 0.0, "unreadable")
        cands = []
        variants = make_variants(img, self.fast)
        for vname, v in variants:
            for langs in self.lang_sets:
                try:
                    items = _get_reader(langs).readtext(v, detail=1, paragraph=False)
                except Exception:
                    continue
                text, conf = _assemble(items, self.min_conf)
                text = clean_text(text)
                c = OCRResult(text, quality(text, conf), f"easyocr-{'+'.join(langs)}:{vname}")
                cands.append(c)
                if c.quality >= self.good_enough:
                    return c
        if self.use_tess:
            try:
                text, conf = self._tess_read(variants[1][1])
                text = clean_text(text)
                cands.append(OCRResult(text, quality(text, conf), f"tesseract-{self.tess_langs}"))
            except Exception as e:
                print(f"[Tesseract disabled: {e}]")
                self.use_tess = False
        if not cands:
            return OCRResult("", 0.0, "none")
        longest = max(len(c.text) for c in cands) or 1
        # prefer clean AND complete: penalise candidates that captured far less text
        return max(cands, key=lambda c: c.quality * (0.7 + 0.3 * min(1.0, len(c.text) / longest)))


_DEFAULT = None


def extract_text(img_path, allow_fallback=True):
    """Compatibility helper: returns (text, engine_name)."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = OCREngine("hindi_hinglish")
    r = _DEFAULT.extract(img_path)
    return r.text, r.engine
