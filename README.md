# Microscopy Image Stitching Pipeline

Pipeline Python untuk merakit (stitching) citra mikroskopi tile menjadi satu mosaic resolusi tinggi, serta memecah (splitting) satu citra menjadi beberapa sub-citra dengan overlap.

Dirancang untuk sampel sputum pewarnaan Ziehl-Neelsen (ZN) untuk deteksi Mycobacterium Tuberculosis (TBC).

---

## Fitur Utama

| Fitur | Keterangan |
|-------|-----------|
| **Flat-Field Correction** | Menghilangkan vignetting (tepi gelap) akibat optik mikroskop menggunakan Gaussian blur pada rata-rata stack |
| **CLAHE** | Contrast Limited Adaptive Histogram Equalization pada channel L (LAB) untuk meningkatkan kontras lokal tanpa memperkuat noise |
| **White Balance** | Normalisasi gray-world per-channel untuk konsistensi warna pewarnaan ZN |
| **Feature Matching** | ORB atau SIFT dengan Lowe's ratio test dan RANSAC homography |
| **Multi-Band Blending** | Laplacian pyramid blending (Burt & Adelson, 1983) untuk transisi seamless |
| **Translation Alignment** | Mode alignment rigid (tanpa distorsi perspektif) untuk citra hasil split |
| **Phase Correlation** | Alignment berbasis FFT untuk estimasi translasi sub-pixel |
| **Image Splitting** | Memecah 1 citra menjadi grid sub-citra dengan overlap yang dapat dikonfigurasi |

---

## Struktur Proyek

```
project_stitch/
├── main.py                 # Entry point pipeline stitching
├── split_image.py          # Entry point splitting citra
├── src/
│   ├── config.py           # Konfigurasi CLI & parameter
│   ├── preprocessing.py    # Flat-field, CLAHE, white balance
│   ├── feature_engine.py   # Deteksi fitur, matching, alignment
│   ├── stitcher.py         # Mesin stitching grid-based
│   ├── blender.py          # Multi-band & linear blending
│   ├── quality.py          # Metrik kualitas mosaic
│   └── logger.py           # Logging
├── requirements.txt
└── README.md
```

---

## Instalasi

```bash
pip install -r requirements.txt
```

Dependensi utama: `opencv-python`, `numpy`

---

## Metode yang Digunakan

### 1. Preprocessing

#### Flat-Field Correction
Mengoreksi ketidakseragaman iluminasi mikroskop (vignetting). Estimasi profil iluminasi dilakukan dengan:
1. Rata-rata semua tile → citra mean
2. Gaussian blur berat (σ = max(h,w)/3) → profil flat-field
3. Setiap tile dibagi profil flat-field lalu dikali intensitas rata-rata

> **Referensi:** Preibisch et al., "Globally optimal stitching of tiled 3D microscopic image acquisitions", *Bioinformatics* 2009

#### CLAHE (Contrast Limited Adaptive Histogram Equalization)
Meningkatkan kontras lokal tanpa merusak warna ZN stain:
- Konversi BGR → LAB
- CLAHE diterapkan hanya pada channel L (luminance)
- Konversi kembali LAB → BGR

#### White Balance (Gray-World)
Normalisasi rata-rata per-channel (B, G, R) ke nilai abu-abu rata-rata global, memastikan konsistensi warna antar tile.

### 2. Feature Detection & Matching

| Metode | Deskripsi | Kegunaan |
|--------|-----------|----------|
| **ORB** | Oriented FAST + Rotated BRIEF (binary descriptor) | Cepat, cocok untuk real-time |
| **SIFT** | Scale-Invariant Feature Transform (float descriptor) | Lebih akurat, cocok untuk citra medis |

**Proses matching:**
1. Deteksi keypoint pada grayscale
2. Komputasi descriptor
3. BFMatcher dengan kNN (k=2)
4. **Lowe's ratio test** (threshold 0.75) — filter match ambigu
5. **RANSAC** — estimasi transformasi geometrik, buang outlier

### 3. Alignment Mode

| Mode | Metode | DOF | Cocok Untuk |
|------|--------|-----|-------------|
| `homography` | `cv2.findHomography` + RANSAC | 8 (perspektif penuh) | Scan mikroskop asli |
| `translation` | `cv2.estimateAffinePartial2D` | 4 (translasi+rotasi+skala) | Citra hasil split |
| `phase` | `cv2.phaseCorrelate` (FFT) | 2 (translasi murni) | Crop identik |

### 4. Stitching Strategy (Grid-Based)

Dua fase:
1. **Row Stitching** — tile dalam satu baris dirangkai horizontal (kiri→kanan)
2. **Column Stitching** — strip baris disusun vertikal (atas→bawah)

Pola scan: `raster` (semua baris kiri→kanan) atau `snake` (baris ganjil dibalik).

### 5. Blending

| Mode | Metode | Kualitas |
|------|--------|----------|
| `multiband` | Laplacian pyramid blending | Terbaik — menghilangkan seam |
| `linear` | Feathered alpha (distance transform) | Baik, cepat |
| `none` | Direct overlay | Debugging |

### 6. Image Splitting

Memecah satu citra menjadi grid tile dengan overlap:
```
tile_width  = W / (1 + (cols - 1) × (1 - overlap))
tile_height = H / (1 + (rows - 1) × (1 - overlap))
stride_x    = tile_width × (1 - overlap)
stride_y    = tile_height × (1 - overlap)
```

---

## Penggunaan

### Scenario 1: Stitching Mosaic

```bash
# Basic — stitch semua gambar dalam folder
python main.py --input 25022602A-417

# Advanced — SIFT detector, grid 16 kolom
python main.py --input 25022602A-417 --grid-cols 16 --detector sift --blend multiband
```

### Scenario 2: Split Image

```bash
# Pecah 1 gambar menjadi 20 tile (4×5) dengan 50% overlap
python split_image.py --input path/to/image.jpg --output output_split --rows 5 --cols 4 --overlap 0.5
```

### Scenario 3: Re-Stitch Split Images

```bash
# Stitch kembali gambar yang sudah di-split (gunakan translation mode)
python main.py --input output_split/IMG_5743 --output output_mosaic \
    --filename IMG_5743_fixed.jpg \
    --grid-cols 4 --overlap 0.5 \
    --align-mode translation --detector sift
```

### Semua Argumen CLI

#### `main.py` (Stitcher)

| Argumen | Default | Keterangan |
|---------|---------|-----------|
| `--input`, `-i` | *(wajib)* | Folder berisi tile images |
| `--output`, `-o` | `output_mosaic` | Folder output |
| `--filename`, `-f` | `mosaic_result.jpg` | Nama file output |
| `--grid-cols`, `-g` | auto-detect | Jumlah kolom grid |
| `--overlap` | `0.15` | Fraksi overlap tile (0.0–1.0) |
| `--scan-direction` | `raster` | Pola scan: `raster` / `snake` |
| `--resize`, `-r` | `1.0` | Faktor resize (0.1–1.0) |
| `--detector` | `orb` | Feature detector: `orb` / `sift` |
| `--align-mode` | `homography` | Mode alignment: `homography` / `translation` / `phase` |
| `--blend` | `multiband` | Blending: `multiband` / `linear` / `none` |
| `--no-flat-field` | — | Skip flat-field correction |
| `--no-clahe` | — | Skip CLAHE |
| `--no-quality` | — | Skip quality metrics |

#### `split_image.py` (Splitter)

| Argumen | Default | Keterangan |
|---------|---------|-----------|
| `--input`, `-i` | *(wajib)* | Path ke file gambar sumber |
| `--output`, `-o` | `output_split` | Folder output |
| `--rows`, `-r` | `5` | Jumlah baris grid |
| `--cols`, `-c` | `4` | Jumlah kolom grid |
| `--overlap` | `0.5` | Fraksi overlap (0.0–1.0) |
| `--format`, `-f` | `jpg` | Format output: `jpg` / `png` / `tif` |
| `--quality`, `-q` | `95` | Kualitas JPEG (1–100) |

---

## Troubleshooting

- **Log detail** tersedia di `logs/stitcher.log`
- **Memory error**: Gunakan `--resize 0.5` untuk mengurangi ukuran
- **Kualitas buruk pada citra split**: Gunakan `--align-mode translation --overlap 0.5`
- **Feature matching gagal**: Coba `--detector sift` atau turunkan `--min-matches`

---

## Referensi

1. Preibisch et al., "Globally optimal stitching of tiled 3D microscopic image acquisitions", *Bioinformatics* 2009
2. Chalfoun et al., "MIST: Accurate and Scalable Microscopy Image Stitching Tool", *Scientific Reports* 2017
3. Burt & Adelson, "A Multiresolution Spline With Application to Image Mosaics and Volume Data", *ACM TOG* 1983
4. Rublee et al., "ORB: An efficient alternative to SIFT or SURF", *ICCV* 2011
5. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", *IJCV* 2004

## License

MIT
