"""
Backend website pengenal sampah (FastAPI).

Jalankan:
    uvicorn app:app --reload
Buka: http://127.0.0.1:8000

Jika sampah_model.keras belum ada, server berjalan dalam MODE DEMO
(hasil acak) supaya tampilan website bisa dicoba lebih dulu.
"""
import io
import json
import os
import random

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

MODEL_PATH = "sampah_model.keras"
LABELS_PATH = "labels.json"
IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.60

# Informasi tindak lanjut per kategori (sesuaikan dengan kategori datasetmu)
INFO = {
    "plastic":   {"nama": "Plastik",   "jenis": "Anorganik",
                  "saran": "Kosongkan dan bilas, lalu masukkan ke tempat sampah anorganik atau bank sampah."},
    "paper":     {"nama": "Kertas",    "jenis": "Anorganik",
                  "saran": "Pastikan kering dan tidak berminyak, lalu kumpulkan untuk didaur ulang."},
    "cardboard": {"nama": "Kardus",    "jenis": "Anorganik",
                  "saran": "Lipat hingga pipih, jaga tetap kering, lalu setor ke pengepul."},
    "glass":     {"nama": "Kaca",      "jenis": "Anorganik",
                  "saran": "Bungkus hati-hati agar tidak melukai petugas, pisahkan dari sampah lain."},
    "metal":     {"nama": "Logam",     "jenis": "Anorganik",
                  "saran": "Bilas bila bekas makanan, lalu setor ke pengepul logam."},
    "trash":     {"nama": "Residu",    "jenis": "Residu",
                  "saran": "Tidak bisa didaur ulang, buang ke tempat sampah residu."},
    "biological": {"nama": "Organik", "jenis": "Organik",
                   "saran": "Bisa dijadikan kompos atau pakan maggot."},
    "battery":    {"nama": "Baterai", "jenis": "B3 (berbahaya)",
                   "saran": "Jangan dibuang ke tempat sampah biasa. Setorkan ke titik pengumpulan limbah elektronik/B3."},
    "clothes":    {"nama": "Pakaian", "jenis": "Tekstil",
                   "saran": "Donasikan jika masih layak pakai, atau olah menjadi kain lap atau kerajinan."},
}

app = FastAPI(title="Pengenal Sampah")

from fastapi.staticfiles import StaticFiles

if os.path.isdir("Sdg"):
    app.mount("/Sdg", StaticFiles(directory="Sdg"), name="Sdg")

# CORS: hanya perlu jika index.html dipasang di hosting terpisah (Netlify dsb.).
# Isi variabel lingkungan ALLOWED_ORIGINS, contoh: "https://situsmu.netlify.app"
_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
if _origins:
    from fastapi.middleware.cors import CORSMiddleware

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

# ---- Muat model (jika ada) ----
model = None
labels = ["plastic", "paper", "cardboard", "glass", "metal", "trash", "biological", "battery", "clothes"]
demo_mode = True

if os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
    import keras

    model = keras.models.load_model(MODEL_PATH)
    with open(LABELS_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    demo_mode = False
    print("Model dimuat:", labels)
else:
    print("PERINGATAN: model belum ditemukan, berjalan dalam MODE DEMO.")


def info_for(label: str) -> dict:
    return INFO.get(label.lower(), {
        "nama": label.capitalize(), "jenis": "-",
        "saran": "Belum ada saran untuk kategori ini.",
    })


def predict(img: Image.Image) -> np.ndarray:
    if demo_mode:
        p = np.random.dirichlet(np.ones(len(labels)))
        return p
    img = img.convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype="float32"), 0)  # piksel 0-255
    return model.predict(arr, verbose=0)[0]


@app.get("/")
def index():
    return FileResponse("index.html", headers={"Cache-Control": "no-store"})


@app.get("/status")
def status():
    return {"demo_mode": demo_mode, "kategori": labels}


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(400, "File harus berupa gambar.")
    data = await file.read()
    if len(data) > 8 * 1024 * 1024:
        raise HTTPException(413, "Ukuran gambar maksimal 8 MB.")
    try:
        img = Image.open(io.BytesIO(data))
    except Exception:
        raise HTTPException(400, "Gambar tidak bisa dibaca.")

    probs = predict(img)
    order = np.argsort(probs)[::-1][:3]
    top = [
        {"label": labels[i], "nama": info_for(labels[i])["nama"],
         "prob": round(float(probs[i]), 4)}
        for i in order
    ]
    best = top[0]
    yakin = best["prob"] >= CONFIDENCE_THRESHOLD
    detail = info_for(best["label"])
    return {
        "demo_mode": demo_mode,
        "yakin": yakin,
        "hasil": best["nama"] if yakin else "Tidak yakin",
        "jenis": detail["jenis"] if yakin else "-",
        "saran": detail["saran"] if yakin else
                 "Coba foto ulang dengan pencahayaan lebih terang dan objek lebih dekat.",
        "top3": top,
    }
