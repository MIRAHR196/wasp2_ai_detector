# 🔍 WASP-2 (AI Button) — Multimodal & Deepfake AI-Detector

**wasp-2.com (AI Button)** loyihasi uchun ishlab chiqilgan **AI-generated** matn, rasm (deepfake) va videolarni aniqlovchi tizim.

🤗 **Hugging Face Model:** [Mirahror/wasp2-deepfake-detector](https://huggingface.co/Mirahror/wasp2-deepfake-detector)

---

## 1. Arxitektura va Tanlangan Modellar

- **Rasm va Deepfake v2 (`WASP2DeepfakeDetector` — Dual-Branch):**
  - **RGB Tarmog‘i:** `facebook/convnext-tiny-224` (`Apache-2.0`) — obyekt tuzilishi va semantik xususiyatlarni ajratadi.
  - **Chastota va Tekstura Tarmog‘i (`FrequencyTextureBranch`):** **2D FFT** log-magnituda spektri + **High-Pass (Laplacian / Checkerboard)** qoldiq filtrlari — AI generatorlar qoldiradigan spektral to‘lqinlar va sun’iy teksturani ushlaydi.
- **Matn (`FacebookAI/xlm-roberta-base` + LoRA/PEFT):** 94 ta til (ingliz va rus tillari) uchun moslashtirilgan.
- **Video (Frame-by-Frame):** `OpenCV` orqali sekundiga 1 ta kadr ajratilib, rasm modeli orqali o‘rtacha AI ehtimolligi hisoblanadi.

---

## 2. Datasetlar va Augmentatsiya

- **Rasm / Deepfake v2 (6 000 ta, 50% Real / 50% AI):**
  - `ethz/food101` (haqiqiy kamera suratlari)
  - `Hemg/AI-Generated-vs-Real-Images-Datasets`
  - `Parveshiiii/AI-vs-Real`
  - **Augmentatsiya:** JPEG siqish (`quality=50–92`), tasodifiy resize va Gaussian Blur — ijtimoiy tarmoq siqishlariga chidamlilik uchun.
- **Matn:** `iitolstykh/LLMTrace_classification` (ingliz va rus tillari, 50% Human / 50% AI).

---

## 3. Fine-tuning Natijalari (Oldin vs Keyin)

| Model | Bosqich | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Matn** (`xlm-roberta-base` + LoRA) | Fine-tuning'dan oldin | 0.5150 | 0.5150 | 1.0000 | 0.6799 | — |
| | Fine-tuning'dan keyin | **0.7833** | **0.7178** | **0.9547** | **0.8194** | — |
| **Rasm / Deepfake v2** (`Dual-Branch`) | Fine-tuning'dan oldin | 0.5086 | — | — | 0.5969 | 0.6196 |
| | Fine-tuning'dan keyin | **0.9505** | **0.9585** | **0.9244** | **0.9412** | **0.9917** |

---

## 4. Ishga Tushirish

### A) FastAPI Server (`wasp-2.com` kengaytmasi uchun)
1. [Hugging Face Hub](https://huggingface.co/Mirahror/wasp2-deepfake-detector) dan `wasp2_dualbranch_best.pt` va `preprocessor_config.json` fayllarini loyiha papkasiga yuklab oling.
2. Kutubxonalarni o‘rnating va serverni ishga tushiring:
```bash
pip install fastapi uvicorn python-multipart httpx torch transformers pillow
uvicorn api_server:app --host 0.0.0.0 --port 8000
```
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **Endpointlar:** `GET /health`, `POST /predict/file`, `POST /predict/url`

### B) Streamlit Demo (`app.py`)
```bash
pip install -r requirements.txt
streamlit run app.py
```
