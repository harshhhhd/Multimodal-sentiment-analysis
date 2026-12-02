# NeuralInsight — Multimodal Sentiment Analysis

Multimodal sentiment analysis for **English, Hindi (Devanagari), and Hinglish** memes and text reviews. Combines **IndicBERT** (text) and **ViT** (image) with attention-based and concatenation fusion, alongside a **hybrid offline OCR pipeline (RapidOCR + EasyOCR)** and a full-stack **Flask web application**.

---

## Features

- **Multimodal Sentiment Classification:** Classifies memes into **Positive**, **Neutral**, or **Negative** with calibrated confidence scores using:
  - **Text Encoder:** `ai4bharat/indic-bert` ([src/models/text_encoder.py](src/models/text_encoder.py))
  - **Image Encoder:** `google/vit-base-patch16-224` ([src/models/image_encoder.py](src/models/image_encoder.py))
  - **Fusion Strategies:** `attention`, `concat`, `text_only`, and `image_only` ([src/models/fusion_model.py](src/models/fusion_model.py))
- **Hybrid Multilingual OCR:** 100% local/offline text extraction from meme images using **RapidOCR (PP-OCRv4)** with **EasyOCR (`hi + en` / `en`)** fallback, image upscaling/CLAHE contrast enhancement, and watermark/noise cleanup ([src/ocr/local_ocr.py](src/ocr/local_ocr.py), [src/ocr/vision_ocr.py](src/ocr/vision_ocr.py)).
- **Auto-OCR Live Prediction:** Upload any meme image in the web app without typing text—OCR extracts the embedded caption automatically before running multimodal inference.
- **Review Sentiment Analyzer:** Dedicated Hindi/Hinglish & English text review classifier ([src/review_model.py](src/review_model.py), [scripts/train_review_model.py](scripts/train_review_model.py)).
- **Interactive Web Dashboard:** Flask backend + responsive UI with Dataset Explorer, Live Predict, Reviews Analyzer, Model Training Monitor, and SQLite user authentication ([webapp/](webapp/)).

---

## Project Structure

```text
Multimodal Sentiment Analysis/
├── configs/
│   └── config.yaml              # Training hyperparameters & paths
├── data/
│   ├── raw/                     # Meme & review datasets (ignored in Git)
│   └── processed/               # Processed artifacts (ignored in Git)
├── scripts/
│   ├── extract_text.py          # Parallel batch OCR for meme datasets
│   ├── auto_label.py            # Multimodal weak-labeling (text + ViT emotion + rules)
│   ├── train_review_model.py    # Train review sentiment model
│   └── ...                      # Dataset curation & merge utilities
├── src/
│   ├── models/
│   │   ├── text_encoder.py      # IndicBERT wrapper
│   │   ├── image_encoder.py     # ViT wrapper
│   │   └── fusion_model.py      # Attention / Concat / Unimodal fusion
│   ├── ocr/
│   │   ├── local_ocr.py         # Hybrid RapidOCR + EasyOCR engine
│   │   └── vision_ocr.py        # Unified OCR interface
│   ├── preprocessing/
│   │   ├── text_preprocess.py   # URL/mention/emoji/punctuation cleaning
│   │   └── image_preprocess.py  # Image validation & transforms
│   ├── dataset.py               # PyTorch Multimodal Dataset
│   ├── hinglish_rules.py        # Hinglish/Hindi lexicon & negation rules
│   ├── review_model.py          # Review sentiment pipeline
│   ├── train.py                 # Training loop
│   └── evaluate.py              # Evaluation script
├── tests/
│   └── verify_all.py            # End-to-end API & dataset verification
├── webapp/
│   ├── app.py                   # Flask app factory
│   ├── models.py                # SQLite user auth model
│   ├── routes/                  # API, auth, pages, and reviews blueprints
│   ├── static/                  # CSS, JS, and assets
│   └── templates/               # HTML pages
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
pip install rapidocr-onnxruntime
```

---

## Usage

### 1. Run the Web Application
```bash
python -c "from webapp.app import create_app; create_app().run(debug=True, port=5000)"
```
Open `http://127.0.0.1:5000` in your browser.

### 2. Batch OCR Extraction (Memes)
```bash
python scripts/extract_text.py --dataset hindi_hinglish --fast --workers 3
```

### 3. Multimodal Weak-Labeling (Text + Image Emotion)
```bash
python -m scripts.auto_label --csv data/raw/hindi_hinglish_meme_labels.csv --overwrite
```

### 4. Train & Evaluate Multimodal Models
```bash
python -m src.train --fusion_type text_only
python -m src.train --fusion_type image_only
python -m src.train --fusion_type concat
python -m src.train --fusion_type attention

python -m src.evaluate --fusion_type attention --checkpoint checkpoints/best_attention.pt
```

---

## Team

- **Harsh** — Multimodal Deep Learning Models, Training & Evaluation (`src/models/`, `src/train.py`, `src/evaluate.py`, `src/review_model.py`)
- **Deepanshi** — Dataset Curation, Data Engineering & UI (`data/`, `src/preprocessing/`, `scripts/`, `webapp/templates/`, `webapp/static/`)
- **Devansh** — Multilingual OCR & Text Extraction Pipeline (`src/ocr/`, `scripts/extract_text.py`)
- **Man Pratap** — Full-Stack Web Application & Testing (`webapp/app.py`, `webapp/models.py`, `webapp/routes/`, `tests/verify_all.py`)
