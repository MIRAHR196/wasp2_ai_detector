"""
WASP-2 v2 Deepfake Detector — Hugging Face Hub'ga yuklash skripti
.env faylidan HF_TOKEN ni o'qiydi va model og'irliklarini yuklaydi.

Ishga tushirish:
    pip install -q huggingface_hub
    python upload_to_hf.py
"""

import os
from huggingface_hub import HfApi


def load_hf_token(env_path: str = ".env") -> str:
    token = os.getenv("HF_TOKEN", "").strip()
    if token:
        return token
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("HF_TOKEN="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise ValueError(".env faylida HF_TOKEN topilmadi! Avval HF_TOKEN=hf_... qo'shing.")


def main():
    token = load_hf_token(".env")
    api = HfApi(token=token)

    user_info = api.whoami()
    username = user_info["name"]
    repo_id = f"{username}/wasp2-deepfake-detector"

    print(f"Foydalanuvchi: {username}")
    print(f"Repozitoriy yaratilmoqda/tekshirilmoqda: {repo_id}")
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    files_to_upload = [
        "wasp2_dualbranch_best.pt",
        "preprocessor_config.json",
        "wasp2_metrics.png",
        "api_server.py",
    ]

    for fname in files_to_upload:
        if os.path.exists(fname):
            print(f"Yuklanmoqda: {fname} ...")
            api.upload_file(
                path_or_fileobj=fname,
                path_in_repo=fname,
                repo_id=repo_id,
                repo_type="model",
            )
        else:
            print(f"O'tkazib yuborildi (topilmadi): {fname}")

    model_card = """---
license: apache-2.0
tags:
- deepfake-detection
- ai-image-detection
- convnext
- fft
- wasp-2
---

# WASP-2 (AI Button) v2 — Dual-Branch Deepfake & AI-Image Detector

Dual-branch architecture combining **ConvNeXt-Tiny** (`facebook/convnext-tiny-224`) for RGB features and a **2D FFT + High-Pass** branch for frequency/texture artifacts.

## Test Metrics (Before vs After Fine-Tuning)

| Stage | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (Untrained head) | 0.5086 | — | — | 0.5969 | 0.6196 |
| **Fine-tuned v2 (6 epochs)** | **0.9505** | **0.9585** | **0.9244** | **0.9412** | **0.9917** |
"""
    api.upload_file(
        path_or_fileobj=model_card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )

    print(f"\nTayyor! Model havolasi: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()