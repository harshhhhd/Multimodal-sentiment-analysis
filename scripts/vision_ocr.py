"""
Compatibility shim: keeps `from src.ocr.vision_ocr import extract_text, get_ocr_status, clean_meme_ocr`
working for the web app, but everything now runs locally (no Gemini / Google Vision).
"""
from src.ocr.local_ocr import extract_text, clean_text as clean_meme_ocr  # noqa: F401


def get_ocr_status():
    return {
        "engine": "local (EasyOCR + optional Tesseract)",
        "gemini_vision_enabled": False,
        "google_vision_enabled": False,
    }
