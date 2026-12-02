

import os
import sys
import time
import argparse
import warnings
import pandas as pd
from PIL import Image

import torch
import torchvision.transforms as transforms
from transformers import AutoTokenizer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Suppress harmless PyTorch/Quantization warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from src.ocr.vision_ocr import extract_text, get_ocr_status, clean_meme_ocr
from src.preprocessing.text_preprocess import preprocess_text
from src.models.fusion_model import MultimodalSentimentModel

DATASET_CONFIGS = {
    "english": {
        "csv": os.path.join(PROJECT_ROOT, "data", "raw", "english_meme_labels.csv"),
        "images": os.path.join(PROJECT_ROOT, "data", "raw", "english_meme", "images"),
        "output": os.path.join(PROJECT_ROOT, "data", "raw", "english_multimodal_results.csv")
    },
    "hindi_hinglish": {
        "csv": os.path.join(PROJECT_ROOT, "data", "raw", "hindi_hinglish_meme_labels.csv"),
        "images": os.path.join(PROJECT_ROOT, "data", "raw", "hindi_hinglish_meme"),
        "output": os.path.join(PROJECT_ROOT, "data", "raw", "hindi_hinglish_multimodal_results.csv")
    }
}

SENTIMENT_CLASSES = ["negative", "neutral", "positive"]


def load_multimodal_model():
    """Load the trained Indic-BERT + ViT Co-Attention checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = os.path.join(PROJECT_ROOT, "checkpoints", "best_attention.pt")

    if not os.path.exists(checkpoint_path):
        # Fallback to concat or any available checkpoint
        candidates = [
            os.path.join(PROJECT_ROOT, "checkpoints", "best_concat.pt"),
            os.path.join(PROJECT_ROOT, "checkpoints", "best_text_only.pt")
        ]
        checkpoint_path = next((c for c in candidates if os.path.exists(c)), None)

    if not checkpoint_path:
        raise FileNotFoundError("No trained model checkpoint found in checkpoints/")

    fusion_type = "attention" if "attention" in os.path.basename(checkpoint_path) else "concat"
    print(f"Loading multimodal model ({fusion_type}) from {os.path.basename(checkpoint_path)} on {device}...")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_state = checkpoint.get("model_state_dict", checkpoint)

    model = MultimodalSentimentModel(
        text_model_name="ai4bharat/indic-bert",
        image_model_name="google/vit-base-patch16-224",
        num_classes=3,
        fusion_type=fusion_type,
    )
    model.load_state_dict(model_state)
    model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained("ai4bharat/indic-bert")
    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    return model, tokenizer, img_transform, device, fusion_type


def analyze_dataset(ds_key: str, limit: int = None, update_master: bool = False):
    cfg = DATASET_CONFIGS.get(ds_key)
    if not cfg:
        print(f"Unknown dataset '{ds_key}'. Choose from: english, hindi_hinglish")
        return

    csv_path = cfg["csv"]
    images_dir = cfg["images"]
    out_path = csv_path if update_master else cfg["output"]

    print("\n" + "=" * 70)
    print(f"  Local Multimodal AI Pipeline (Vision OCR + Indic-BERT + ViT)")
    print(f"  Dataset: {ds_key.upper()} | Output: {out_path}")
    print("=" * 70)

    ocr_info = get_ocr_status()
    print(f"  OCR Engine: {ocr_info['engine']}")
    print(f"  Execution Mode: {ocr_info['mode']}")

    model, tokenizer, img_transform, device, fusion_type = load_multimodal_model()

    df = pd.read_csv(csv_path)
    total = min(limit, len(df)) if limit else len(df)
    target_df = df.iloc[:total].copy()

    print(f"Processing {total} memes from {images_dir}...\n")
    t0 = time.time()

    results = []

    for idx, row in target_df.iterrows():
        fname = str(row["image_name"]).strip()
        ground_truth = str(row.get("overall_sentiment", ""))
        existing_text = str(row.get("text_corrected", "") if pd.notna(row.get("text_corrected")) else "")
        img_path = os.path.join(images_dir, fname)

        if not os.path.exists(img_path):
            continue

        # 1. OCR Extraction (Use existing clean text if available, otherwise run Vision OCR)
        if len(existing_text.strip()) > 8 and not any(sym in existing_text for sym in ["~", "|", "\\", "—", "®", "©", "™"]):
            text_used = existing_text
            ocr_engine = "ground_truth_label"
        else:
            text_used, ocr_engine = extract_text(img_path, allow_fallback=True)
            if not text_used or len(text_used.strip()) < 2:
                text_used = existing_text

        text_used = clean_meme_ocr(text_used)
        processed_text = preprocess_text(text_used)

        # 2. Prepare Multimodal Model Inputs
        try:
            pil_img = Image.open(img_path).convert("RGB")
            img_tensor = img_transform(pil_img).unsqueeze(0).to(device)

            encoding = tokenizer(
                processed_text if processed_text else " ",
                padding="max_length",
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )
            input_ids = encoding["input_ids"].to(device)
            attention_mask = encoding["attention_mask"].to(device)

            # 3. Predict Multimodal Sentiment
            with torch.no_grad():
                logits = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=img_tensor)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

            pred_idx = int(probs.argmax())
            predicted_sentiment = SENTIMENT_CLASSES[pred_idx]
            conf_neg = round(float(probs[0]), 4)
            conf_neu = round(float(probs[1]), 4)
            conf_pos = round(float(probs[2]), 4)

        except Exception as e:
            predicted_sentiment = "neutral"
            conf_neg, conf_neu, conf_pos = 0.33, 0.34, 0.33

        results.append({
            "image_name": fname,
            "text_extracted": text_used,
            "predicted_sentiment": predicted_sentiment,
            "ground_truth_sentiment": ground_truth,
            "confidence_negative": conf_neg,
            "confidence_neutral": conf_neu,
            "confidence_positive": conf_pos,
            "ocr_engine": ocr_engine
        })

        if (idx + 1) % 5 == 0 or idx == total - 1:
            elapsed = time.time() - t0
            print(f"  [{idx + 1}/{total}] ({elapsed:.1f}s) Meme: {fname}")
            print(f"     Text: {text_used[:55]}...")
            print(f"     Sentiment: {predicted_sentiment.upper()} (Neg: {conf_neg:.2f}, Neu: {conf_neu:.2f}, Pos: {conf_pos:.2f})")

    res_df = pd.DataFrame(results)
    res_df.to_csv(out_path, index=False, encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"  Analysis Complete! Saved {len(res_df)} rows to: {out_path}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Local Multimodal Vision OCR + Indic-BERT + ViT Analysis")
    parser.add_argument("--dataset", choices=["english", "hindi_hinglish", "all"], default="hindi_hinglish")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--update-master", action="store_true", help="Update master CSV in-place")
    args = parser.parse_args()

    if args.dataset == "all":
        analyze_dataset("english", limit=args.limit, update_master=args.update_master)
        analyze_dataset("hindi_hinglish", limit=args.limit, update_master=args.update_master)
    else:
        analyze_dataset(args.dataset, limit=args.limit, update_master=args.update_master)


if __name__ == "__main__":
    main()
