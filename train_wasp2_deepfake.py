"""
WASP-2 (AI Button) — Primer Deepfake & AI-Image Detection Fine-Tuning
Dual-Branch Architecture: ConvNeXt-Tiny (RGB/Semantic) + 2D FFT & High-Pass Texture Branch
Metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC + Confusion Matrix & ROC Curve
"""

import io
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFilter
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)
from transformers import AutoImageProcessor, AutoModel
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. KONFIGURATSIYA
# ==========================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BACKBONE_NAME = "facebook/convnext-tiny-224"
BATCH_SIZE = 32
EPOCHS = 6
LR_BACKBONE = 2e-5
LR_HEAD = 2e-4
SAMPLES_PER_CLASS = 2500  # 2500 Real + 2500 AI/Deepfake = 5000 rasm (Colab T4 uchun optimal)
SAVE_DIR = "./wasp2_deepfake_freq_model"


# ==========================================
# 2. IJTIMOIY TARMOQ AUGMENTATSIYASI
# ==========================================
def augment_social_media(img: Image.Image, p: float = 0.7) -> Image.Image:
    img = img.convert("RGB")
    if random.random() > p:
        return img

    # Tasodifiy o'lcham kichraytirish (Telegram/Instagram siqishi)
    if random.random() < 0.6:
        scale = random.uniform(0.55, 0.95)
        w = max(128, int(img.width * scale))
        h = max(128, int(img.height * scale))
        img = img.resize((w, h), Image.BILINEAR)

    # Yengil Gaussian Blur
    if random.random() < 0.35:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.0)))

    # JPEG siqish artefaktlari
    if random.random() < 0.8:
        buf = io.BytesIO()
        quality = random.randint(50, 92)
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")

    return img


# ==========================================
# 3. CHASTOTA (FFT) VA TEKSTURA (HIGH-PASS) MODULI
# ==========================================
class FrequencyTextureBranch(nn.Module):
    """
    Rasmning 2D FFT log-magnituda spektrini va High-Pass (SRM-uslubidagi)
    tekstura qoldiqlarini ajratib oluvchi tarmoq.
    """
    def __init__(self, out_dim: int = 256):
        super().__init__()
        # 3 ta qo'lda o'rnatilgan High-Pass filtr (uncanny texture va shovqin uchun)
        hp_kernels = torch.tensor([
            [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],          # Laplacian
            [[-1, 2, -1], [2, -4, 2], [-1, 2, -1]],         # Edge/Checkerboard
            [[0, 0, 0], [-1, 2, -1], [0, 0, 0]],            # Horizontal residual
        ], dtype=torch.float32).unsqueeze(1)  # (3, 1, 3, 3)
        self.register_buffer("hp_kernels", hp_kernels)

        # Kirish: 3 kanal FFT + 3 kanal High-Pass = 6 kanal
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, out_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def extract_fft_spectrum(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W)
        fft = torch.fft.fft2(x, dim=(-2, -1))
        fft_shift = torch.fft.fftshift(fft, dim=(-2, -1))
        mag = torch.log1p(torch.abs(fft_shift))
        # Per-sample normalizatsiya
        mean = mag.mean(dim=(-2, -1), keepdim=True)
        std = mag.std(dim=(-2, -1), keepdim=True) + 1e-6
        return (mag - mean) / std

    def extract_high_pass(self, x: torch.Tensor) -> torch.Tensor:
        gray = x.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        hp = F.conv2d(gray, self.hp_kernels, padding=1)  # (B, 3, H, W)
        return torch.clamp(hp, -3.0, 3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fft_feat = self.extract_fft_spectrum(x)
        hp_feat = self.extract_high_pass(x)
        combined = torch.cat([fft_feat, hp_feat], dim=1)  # (B, 6, H, W)
        return self.encoder(combined)


# ==========================================
# 4. DUAL-BRANCH MODEL (RGB + FREQUENCY)
# ==========================================
class WASP2DeepfakeDetector(nn.Module):
    def __init__(self, backbone_name: str = BACKBONE_NAME):
        super().__init__()
        self.rgb_backbone = AutoModel.from_pretrained(backbone_name)
        rgb_dim = self.rgb_backbone.config.hidden_sizes[-1]  # convnext-tiny uchun 768
        freq_dim = 256

        self.freq_branch = FrequencyTextureBranch(out_dim=freq_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(rgb_dim + freq_dim),
            nn.Dropout(0.3),
            nn.Linear(rgb_dim + freq_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 2),  # 0: Real, 1: AI / Deepfake
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        rgb_out = self.rgb_backbone(pixel_values=pixel_values).pooler_output
        freq_out = self.freq_branch(pixel_values)
        fused = torch.cat([rgb_out, freq_out], dim=1)
        return self.classifier(fused)


# ==========================================
# 5. DATASET YUKLASH (KAGGLE / HUGGING FACE)
# ==========================================
def load_balanced_deepfake_data(limit_per_class: int = SAMPLES_PER_CLASS):
    """
    1) prithivMLmods/Deepfake-vs-Real-60K (Deepfake yuzlar)
    2) Rajarshi-Roy-research/Defactify_Image_Dataset (SD3, SDXL, MJv6, DALL-E 3)
       yoki Parveshiiii/AI-vs-Real fallback sifatida
    """
    real_samples, ai_samples = [], []
    half_limit = limit_per_class // 2

    print("1/2: Deepfake-vs-Real-60K yuklanmoqda (streaming)...")
    try:
        df_stream = load_dataset("prithivMLmods/Deepfake-vs-Real-60K", split="train", streaming=True)
        df_stream = df_stream.shuffle(seed=SEED, buffer_size=200)
        for row in df_stream:
            lbl = row.get("label")  # 0: Fake, 1: Real
            img = row.get("image")
            if img is None:
                continue
            if lbl == 1 and len(real_samples) < half_limit:
                real_samples.append({"image": img.convert("RGB").resize((256, 256)), "label": 0})
            elif lbl == 0 and len(ai_samples) < half_limit:
                ai_samples.append({"image": img.convert("RGB").resize((256, 256)), "label": 1})
            if len(real_samples) >= half_limit and len(ai_samples) >= half_limit:
                break
    except Exception as e:
        print(f"Deepfake-vs-Real-60K yuklashda ogohlantirish: {e}")

    print("2/2: Parveshiiii/AI-vs-Real yuklanmoqda (streaming)...")
    gen_stream = load_dataset("Parveshiiii/AI-vs-Real", split="train", streaming=True)
    gen_stream = gen_stream.shuffle(seed=SEED, buffer_size=200)
    for row in gen_stream:
        raw_lbl = str(row.get("binary_label", "")).lower()
        img = row.get("image")
        if img is None:
            continue
        if "real" in raw_lbl and len(real_samples) < limit_per_class:
            real_samples.append({"image": img.convert("RGB").resize((256, 256)), "label": 0})
        elif ("ai" in raw_lbl or "fake" in raw_lbl) and len(ai_samples) < limit_per_class:
            ai_samples.append({"image": img.convert("RGB").resize((256, 256)), "label": 1})
        if len(real_samples) >= limit_per_class and len(ai_samples) >= limit_per_class:
            break

    all_data = real_samples + ai_samples
    random.shuffle(all_data)
    print(f"Jami yig'ildi: {len(all_data)} ta rasm (Real: {len(real_samples)}, AI/Deepfake: {len(ai_samples)})")
    return all_data


class DeepfakeTorchDataset(Dataset):
    def __init__(self, items, processor, is_train: bool = True):
        self.items = items
        self.processor = processor
        self.is_train = is_train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img = self.items[idx]["image"]
        label = self.items[idx]["label"]
        if self.is_train:
            img = augment_social_media(img, p=0.75)
        inputs = self.processor(images=img, return_tensors="pt")
        return {
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }


# ==========================================
# 6. BAHOLASH FUNKSIYASI (ACC, F1, ROC-AUC)
# ==========================================
@torch.no_grad()
def evaluate_model(model, loader):
    model.eval()
    all_labels, all_probs, all_preds = [], [], []
    for batch in loader:
        px = batch["pixel_values"].to(DEVICE)
        labels = batch["label"].numpy()
        logits = model(px)
        probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        preds = (probs >= 0.5).astype(int)

        all_labels.extend(labels)
        all_probs.extend(probs)
        all_preds.extend(preds)

    acc = accuracy_score(all_labels, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="binary", zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    cm = confusion_matrix(all_labels, all_preds)
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
        "cm": cm,
        "labels": all_labels,
        "probs": all_probs,
    }


def plot_results(metrics, title_prefix="WASP-2 Deepfake Detector"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Confusion Matrix
    sns.heatmap(
        metrics["cm"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Real", "AI/Deepfake"],
        yticklabels=["Real", "AI/Deepfake"],
        ax=axes[0],
    )
    axes[0].set_title(f"{title_prefix} — Confusion Matrix")
    axes[0].set_xlabel("Bashorat")
    axes[0].set_ylabel("Haqiqiy")

    # ROC Curve
    fpr, tpr, _ = roc_curve(metrics["labels"], metrics["probs"])
    axes[1].plot(fpr, tpr, lw=2, label=f"ROC-AUC = {metrics['roc_auc']:.4f}")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[1].set_title(f"{title_prefix} — ROC Curve")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig("wasp2_metrics.png", dpi=150)
    plt.show()


# ==========================================
# 7. ASOSIY O'QITISH PIPELINE
# ==========================================
def main():
    processor = AutoImageProcessor.from_pretrained(BACKBONE_NAME)
    data = load_balanced_deepfake_data(SAMPLES_PER_CLASS)

    labels = [x["label"] for x in data]
    train_data, temp_data = train_test_split(data, test_size=0.3, stratify=labels, random_state=SEED)
    temp_labels = [x["label"] for x in temp_data]
    val_data, test_data = train_test_split(temp_data, test_size=0.5, stratify=temp_labels, random_state=SEED)

    train_loader = DataLoader(DeepfakeTorchDataset(train_data, processor, is_train=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(DeepfakeTorchDataset(val_data, processor, is_train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(DeepfakeTorchDataset(test_data, processor, is_train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = WASP2DeepfakeDetector(BACKBONE_NAME).to(DEVICE)

    print("\n--- Fine-tuning'dan OLDINGI Baseline natija ---")
    base_metrics = evaluate_model(model, test_loader)
    print(f"Accuracy: {base_metrics['accuracy']:.4f} | F1: {base_metrics['f1']:.4f} | ROC-AUC: {base_metrics['roc_auc']:.4f}")

    optimizer = torch.optim.AdamW([
        {"params": model.rgb_backbone.parameters(), "lr": LR_BACKBONE},
        {"params": model.freq_branch.parameters(), "lr": LR_HEAD},
        {"params": model.classifier.parameters(), "lr": LR_HEAD},
    ], weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_auc = 0.0
    os.makedirs(SAVE_DIR, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            px = batch["pixel_values"].to(DEVICE)
            y = batch["label"].to(DEVICE)
            optimizer.zero_grad()
            logits = model(px)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        val_m = evaluate_model(model, val_loader)
        print(
            f"Epoch {epoch}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | "
            f"Val Acc: {val_m['accuracy']:.4f} | Val F1: {val_m['f1']:.4f} | Val AUC: {val_m['roc_auc']:.4f}"
        )

        if val_m["roc_auc"] > best_auc:
            best_auc = val_m["roc_auc"]
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "wasp2_dualbranch_best.pt"))
            processor.save_pretrained(SAVE_DIR)

    print("\n--- Fine-tuning'dan KEYINGI Test natija ---")
    model.load_state_dict(torch.load(os.path.join(SAVE_DIR, "wasp2_dualbranch_best.pt"), map_location=DEVICE))
    final_m = evaluate_model(model, test_loader)
    print(
        f"Accuracy: {final_m['accuracy']:.4f} | Precision: {final_m['precision']:.4f} | "
        f"Recall: {final_m['recall']:.4f} | F1: {final_m['f1']:.4f} | ROC-AUC: {final_m['roc_auc']:.4f}"
    )
    plot_results(final_m)


if __name__ == "__main__":
    main()