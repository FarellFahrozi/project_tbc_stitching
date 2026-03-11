# Panduan Penggunaan Deteksi TBC (YOLOv7)

Dokumen ini menjelaskan cara menggunakan sistem deteksi TBC yang telah direfaktor.

## 1. Persiapan Lingkungan (Prerequisites)

Pastikan dependensi Python sudah terinstall. Proyek ini menggunakan `uv` untuk manajemen paket.

```bash
uv sync
```

Jika tidak menggunakan `uv`, install manual dengan pip:
```bash
pip install -r src/tbc_detection/requirements.txt
```

> **Catatan:** Folder `src/yolov7` harus ada di dalam direktori proyek karena berisi source code model.

## 2. Menjalankan Deteksi

Gunakan script `src/tbc_detection/main_pipeline.py` untuk menjalankan proses deteksi.

### ☁️ Eksekusi di Google Colab
Saat menjalankan di Google Colab, pastikan Anda telah me-*mount* Google Drive untuk mencegah *error* terkait penyimpanan *local / temporary*.

```bash
# Contoh eksekusi dengan membaca data dari Google Drive
!python src/tbc_detection/main_pipeline.py --source "/content/drive/MyDrive/Positif_3+/25006901A4-265" --weights "./models/best.pt" --conf 0.25
```

### Perintah Dasar (Lokal)

```bash
uv run python src/tbc_detection/main_pipeline.py --source "PATH_KE_GAMBAR_ATAU_FOLDER"
```

### Argumen Penting

| Argumen | Deskripsi | Default |
| :--- | :--- | :--- |
| `--source` | Path ke file gambar, video, atau folder dataset. | Wajib |
| `--weights` | Path ke file model `.pt`. | `models/best.pt` |
| `--conf` | Confidence threshold (batas keyakinan minimal). | `0.25` |
| `--download-data` | Download dataset dari Roboflow (perlu API KEY). | `False` |

### Contoh Penggunaan

**1. Mendeteksi Dataset Lokal (Contoh `Positif 3+`)**
```bash
uv run python src/tbc_detection/main_pipeline.py --source "Positif 3+/25006901A4-265" --weights "models/best.pt" --conf 0.25
```

**2. Mendeteksi Satu Gambar**
```bash
uv run python src/tbc_detection/main_pipeline.py --source "test_image.jpg"
```

**3. Download Data dari Roboflow & Deteksi**
```bash
# Pastikan ROBOFLOW_API_KEY sudah diset di environment variables
uv run python src/tbc_detection/main_pipeline.py --download-data --source "datasets/tes-j15gl-v11/test/images"
```

## 3. Workflow "Detect then Stitch" (Akurat untuk Mosaic)

Jika Anda ingin mendeteksi bakteri pada gambar area besar (Mosaic), jangan langsung mendeteksi gambar hasil mosaic. Gunakan script `src/detect_and_stitch.py` untuk menjalankan deteksi pada potongan gambar (per-image) lalu menggabungkannya ke gambar mosaic beserta titik koordinatnya secara akurat 100%.

### Perintah Dasar
```bash
uv run python src/detect_and_stitch.py --input "PATH_KE_FOLDER_GAMBAR_RAW" --output "PATH_OUTPUT_FOLDER"
```

### Contoh Penggunaan
```bash
uv run python src/detect_and_stitch.py --input "datasets/tb3+/25000901A3-203" --output "runs/detect_stitch" --conf 0.25
```

Script ini akan otomatis:
1. Menjalankan deteksi YOLO pada tiap gambar didalam folder.
2. Melakukan stitching / mosaic pada gambar-gambar tersebut.
3. Melakukan transformasi koordinat dari setiap gambar kedalam koordinat gambar gigapixel mosaic secara proporsional.
4. Menghasilkan gambar mosaic baru yang sudah di-annotasi `AFB` beserta file `.txt` labelnya.
5. Memberikan laporan ringkasan TBC (*Classification Result*).

## 4. Memahami Hasil Output

Setelah proses selesai, hasil deteksi akan disimpan di folder `runs/detect/exp*` (nama folder akan bertambah setiap kali dijalankan, misal `exp`, `exp2`, `exp3`). Atau jika menggunakan mode "Detect then Stitch", hasilnya ada di direktori output yang di tentukan (contoh: `runs/detect_stitch`).

Di dalam folder tersebut terdapat:
- **`*.jpg`**: Gambar asli yang telah diberi kotak deteksi (bounding box).
- **`labels/*.txt`**: File teks berisi koordinat deteksi.
- **`crop/`**: (Jika diaktifkan) Folder berisi potongan gambar bakteri (AFB) yang terdeteksi.

### Laporan di Terminal
Di akhir proses, terminal akan menampilkan ringkasan seperti berikut:

```text
=============================================
               RESULT [Yolov7]
=============================================
Total Field of View          : 20 images
Total Boxes (Cropped)        : 34 AFB
=============================================
               RESULT [Yolov7_opt]
=============================================
Total FoVs(+)                : 16  FoVs
Total FoVs(-)                : 4  FoVs
Av AFB/FoVs(+)               : 3 AFB/FoVs(+)
Classification Result        : TB 1+ 
---------------------------------------------
```
- **Total Boxes**: Jumlah bakteri yang terdeteksi.
- **Classification Result**: Klasifikasi tingkat keparahan TBC (Negatif, Scanty, 1+, 2+, 3+).

## 5. Troubleshooting Umum

**Error: `YOLOv7 modules not found`**
- Pastikan folder `src/yolov7` ada. Jika hilang, clone ulang: `git clone https://github.com/WongKinYiu/yolov7.git src/yolov7`
- Pastikan Anda menjalankan perintah dari root folder proyek (`project_stitch_tier3`).

**Error: `WeightsUnpickler error`**
- Ini terjadi karena kebijakan keamanan baru di PyTorch. Script `detect.py` dan `yolov7` sudah dipatch untuk menangani ini secara otomatis. Pastikan menggunakan code terbaru.
