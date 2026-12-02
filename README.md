# Pengenal Sampah (Python + FastAPI + TensorFlow)

Website untuk mengenali jenis sampah dari foto (upload atau kamera) beserta saran cara membuangnya.

## Isi proyek
| File | Fungsi |
|---|---|
| `train.py` | Melatih model (MobileNetV2, transfer learning) |
| `app.py` | Backend FastAPI + endpoint `/predict` |
| `index.html` | Tampilan website (upload, kamera, hasil) |
| `requirements.txt` | Daftar library |

## 1. Instalasi
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Coba tampilan dulu (mode demo)
```bash
uvicorn app:app --reload
```
Buka http://127.0.0.1:8000. Selama model belum ada, hasil masih acak dan ada
peringatan "Mode demo" di halaman.

## 3. Siapkan dataset
Unduh salah satu dataset (cari di Kaggle):
- **Garbage Classification** (6 kelas: cardboard, glass, metal, paper, plastic, trash)
- **TrashNet**

Susun seperti ini:
```
dataset/
  plastic/   *.jpg
  paper/     *.jpg
  glass/     *.jpg
  metal/     *.jpg
  cardboard/ *.jpg
  trash/     *.jpg
```
Nama folder harus sama dengan kunci di `INFO` pada `app.py`
(atau tambahkan kunci baru, misalnya `organic`).

## 4. Latih model
```bash
python train.py
```
Menghasilkan `sampah_model.keras` dan `labels.json`. Tanpa GPU, pelatihan bisa
lambat; gunakan **Google Colab** (Runtime -> GPU), lalu unduh kedua file
hasilnya ke folder proyek.

## 5. Jalankan website dengan model asli
```bash
uvicorn app:app --reload
```
Peringatan mode demo akan hilang.

## 6. Deploy (opsional)
- **Render / Railway**: start command `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Catatan: kamera di browser hanya jalan lewat **HTTPS** (atau `localhost`).

## Tips meningkatkan akurasi
- Tambahkan foto sampah yang kamu ambil sendiri dengan HP.
- Tambahkan kelas `organic` (sisa makanan/daun) karena dataset di atas tidak memilikinya.
- Cek foto yang salah tebak, lalu tambah data untuk kategori tersebut.
- Ubah `CONFIDENCE_THRESHOLD` di `app.py` sesuai kebutuhan.
