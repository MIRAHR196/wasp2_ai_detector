"""
WASP-2 (AI Button) — FastAPI Inference Server
Rasm fayli yoki URL orqali Dual-Branch (RGB + 2D FFT & High-Pass) deepfake/AI deteksiyasi.
Ishga tushirish:
    pip install fastapi uvicorn python-multipart httpx torch transformers pillow
    uvicorn api_server:app --host 0.0.0.0 --port 8000
"""

import io
import os
import time
from contextlib import asynccontextmanager

import httpx
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, HttpUrl
from transformers import AutoImageProcessor, AutoModel

# ==========================================
# KONFIGURATSIYA
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BACKBONE_NAME = "facebook/convnext-tiny-224"
MODEL_DIR = os.getenv("WASP2_MODEL_DIR", ".")
WEIGHTS_PATH = os.path.join(MODEL_DIR, "wasp2_dualbranch_best.pt")

HTTP_MESSAGES = {
    200: "Hammasi zo‘r, aka, ko‘ngildagidek bo‘ldi!",
    400: "Nima deganingizni tushunmadim, o‘zbekchada tushunarliroq yozing!",
    404: "Qidirdik, qidirdik — bunaqa narsa umuman yo‘q ekan.",
    415: "Bu fayl rasmga o‘xshamayapti, JPG/PNG/WEBP yuboring!",
    500: "Ichkarida nimadir tars etib sinib ketdi, ustalar tuzatyapti.",
    503: "Hozir tushlik vaqti, model hali yuklanmagan — birozdan keyin xabar oling.",
}


# ==========================================
# DUAL-BRANCH MODEL ARXITEKTURASI
# ==========================================
class FrequencyTextureBranch(nn.Module):
    def __init__(self, out_dim: int = 256):
        super().__init__()
        hp_kernels = torch.tensor([
            [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
            [[-1, 2, -1], [2, -4, 2], [-1, 2, -1]],
            [[0, 0, 0], [-1, 2, -1], [0, 0, 0]],
        ], dtype=torch.float32).unsqueeze(1)
        self.register_buffer("hp_kernels", hp_kernels)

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
        fft = torch.fft.fft2(x, dim=(-2, -1))
        fft_shift = torch.fft.fftshift(fft, dim=(-2, -1))
        mag = torch.log1p(torch.abs(fft_shift))
        mean = mag.mean(dim=(-2, -1), keepdim=True)
        std = mag.std(dim=(-2, -1), keepdim=True) + 1e-6
        return (mag - mean) / std

    def extract_high_pass(self, x: torch.Tensor) -> torch.Tensor:
        gray = x.mean(dim=1, keepdim=True)
        hp = F.conv2d(gray, self.hp_kernels, padding=1)
        return torch.clamp(hp, -3.0, 3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fft_feat = self.extract_fft_spectrum(x)
        hp_feat = self.extract_high_pass(x)
        return self.encoder(torch.cat([fft_feat, hp_feat], dim=1))


class WASP2DeepfakeDetector(nn.Module):
    def __init__(self, backbone_name: str = BACKBONE_NAME):
        super().__init__()
        self.rgb_backbone = AutoModel.from_pretrained(backbone_name)
        rgb_dim = self.rgb_backbone.config.hidden_sizes[-1]
        self.freq_branch = FrequencyTextureBranch(out_dim=256)
        self.classifier = nn.Sequential(
            nn.LayerNorm(rgb_dim + 256),
            nn.Dropout(0.3),
            nn.Linear(rgb_dim + 256, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 2),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        rgb_out = self.rgb_backbone(pixel_values=pixel_values).pooler_output
        freq_out = self.freq_branch(pixel_values)
        return self.classifier(torch.cat([rgb_out, freq_out], dim=1))


# ==========================================
# GLOBAL STATE & LIFESPAN
# ==========================================
state = {"model": None, "processor": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.path.exists(WEIGHTS_PATH):
        proc_path = MODEL_DIR if os.path.exists(os.path.join(MODEL_DIR, "preprocessor_config.json")) else BACKBONE_NAME
        state["processor"] = AutoImageProcessor.from_pretrained(proc_path)
        model = WASP2DeepfakeDetector(BACKBONE_NAME)
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
        state["model"] = model.to(DEVICE).eval()
    yield
    state.clear()


app = FastAPI(
    title="WASP-2 AI Button Detector API",
    version="2.0.0",
    lifespan=lifespan,
)

# Chrome kengaytma (wasp-2.com) uchun CORS ruxsati
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class URLRequest(BaseModel):
    image_url: HttpUrl
    threshold: float = 0.5


def run_inference(pil_img: Image.Image, threshold: float = 0.5) -> dict:
    if state["model"] is None or state["processor"] is None:
        raise HTTPException(status_code=503, detail=HTTP_MESSAGES[503])

    t0 = time.perf_counter()
    img = pil_img.convert("RGB").resize((256, 256))
    inputs = state["processor"](images=img, return_tensors="pt")
    px = inputs["pixel_values"].to(DEVICE)

    with torch.no_grad():
        logits = state["model"](px)
        probs = F.softmax(logits, dim=-1)[0]

    real_prob = round(probs[0].item() * 100, 2)
    ai_prob = round(probs[1].item() * 100, 2)
    is_ai = (probs[1].item() >= threshold)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "status": 200,
        "message": HTTP_MESSAGES[200],
        "verdict": "AI-Generated" if is_ai else "Real",
        "is_ai": is_ai,
        "confidence": ai_prob if is_ai else real_prob,
        "ai_probability": ai_prob,
        "real_probability": real_prob,
        "latency_ms": latency_ms,
    }


@app.get("/health")
def health():
    if state["model"] is None:
        raise HTTPException(status_code=503, detail=HTTP_MESSAGES[503])
    return {
        "status": 200,
        "message": HTTP_MESSAGES[200],
        "device": DEVICE,
        "model_loaded": True,
    }


@app.post("/predict/file")
async def predict_file(
    file: UploadFile = File(...),
    threshold: float = Query(0.5, ge=0.05, le=0.95),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail=HTTP_MESSAGES[415])
    try:
        raw = await file.read()
        img = Image.open(io.BytesIO(raw))
    except Exception:
        raise HTTPException(status_code=400, detail=HTTP_MESSAGES[400])

    return run_inference(img, threshold=threshold)


@app.post("/predict/url")
async def predict_url(payload: URLRequest):
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            resp = await client.get(str(payload.image_url))
        if resp.status_code == 404:
            raise HTTPException(status_code=404, detail=HTTP_MESSAGES[404])
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail=HTTP_MESSAGES[400])

    return run_inference(img, threshold=payload.threshold)