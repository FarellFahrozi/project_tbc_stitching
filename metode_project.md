# Rangkuman Metode Project Image Stitching (Tier 2 Hybrid)

Dokumen ini merinci metode teknis yang digunakan dalam pipeline pemrosesan gambar mikroskopi TBC untuk menghasilkan mosaik gambar yang akurat dan mulus.

---

## 1. Strategi Penjajaran (Alignment Strategy)
Project ini menggunakan pendekatan **Tier 2 Hybrid**, yang menggabungkan dua metode utama:

### A. Feature-based Alignment (Pencocokan Fitur)
- **LoFTR (Local Feature Transformer)**: Menggunakan deep learning (via pustaka Kornia) untuk mencocokkan fitur secara langsung tanpa detektor fitur tradisional. Sangat efektif untuk area dengan tekstur yang kompleks.
- **SIFT (Scale-Invariant Feature Transform)**: Digunakan sebagai *fallback* (cadangan) jika GPU tidak tersedia atau jika LoFTR gagal menemukan kecocokan yang cukup.

### B. Grid-based Positioning (Posisi Berbasis Grid)
Jika pencocokan fitur gagal (karena tekstur yang terlalu seragam/berulang), sistem akan beralih ke estimasi posisi berbasis grid menggunakan input jumlah baris (`rows`) dan kolom (`cols`).

---

## 2. Optimasi Akurasi (Global Optimization)
Untuk mencegah akumulasi kesalahan (drift) dan efek gambar yang "melompat", project ini mengimplementasikan:

### Global Least Squares Optimization
Sistem tidak menjajakan tile satu per satu secara berurutan, melainkan mengumpulkan semua batasan pergeseran antar tetangga (constraints) dan menyelesaikannya secara serentak menggunakan metode **Least Squares**. Ini memastikan seluruh grid tetap stabil secara struktural.

### Phase Correlation Refinement
Di setiap area tumpang tindih (overlap), sistem menjalankan **Phase Correlation** dengan **Hann Windowing**. Metode ini bekerja di domain frekuensi untuk mendeteksi pergeseran sub-piksel secara sangat presisi, bahkan pada gambar dengan kontras rendah.

---

## 3. Teknik Blending (Penyatuan Gambar)
Untuk menghilangkan garis irisan (seams) dan perbedaan eksposur, digunakan teknik **Multi-band Laplacian Pyramid Blending**:

- **Laplacian Pyramid**: Gambar dipecah menjadi beberapa level frekuensi (rendah ke tinggi). Frekuensi rendah (warna/penerangan) disatukan dengan transisi yang lebar dan halus, sementara frekuensi tinggi (detail/tekstur) disatukan dengan transisi yang lebih tajam.
- **Smooth-step Weight Maps**: Menggunakan fungsi polinomial $3x^2 - 2x^3$ untuk peta bobot, menciptakan gradien transisi yang jauh lebih alami dibandingkan linear ramp biasa.
- **Mask Dilation**: Setiap tile diperluas secara otomatis sebanyak 1-2 piksel (dilasi) untuk menutup celah sub-piksel yang seringkali muncul sebagai garis hitam tipis pada hasil akhir.

---

## 4. Pra-pemrosesan & Pasca-pemrosesan
- **CLAHE (Contrast Limited Adaptive Histogram Equalization)**: Digunakan untuk menyeimbangkan kontras pada tile sebelum dilakukan pencocokan fitur agar detail lebih terlihat.
- **Post-process Enhancement**: Melakukan pemotongan otomatis area hitam di pinggiran mosaik dan penyesuaian kontras akhir untuk hasil yang siap digunakan dalam diagnosis.

---

## 5. Daftar Pustaka Ilmiah (Scientific References)

Berikut adalah referensi kunci yang menjadi dasar algoritma dalam project ini:

1.  **LoFTR (Feature Matching)**: Sun, J., Zeghidour, N., d'Ascoli, S., & Touvron, H. (2021). **LoFTR: Detector-Free Local Feature Matching with Transformers**. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*.
2.  **SIFT (Feature Detector)**: Lowe, D. G. (2004). **Distinctive Image Features from Scale-Invariant Keypoints**. *International Journal of Computer Vision (IJCV)*, 60(2), 91-110.
3.  **Multi-band Blending**: Burt, P. J., & Adelson, E. H. (1983). **A Multiresolution Spline with Application to Image Mosaics**. *ACM Transactions on Graphics (TOG)*, 2(4), 217-236.
4.  **Phase Correlation**: Kuglin, C. D., & Hines, D. C. (1975). **The Phase Correlation Image Alignment Method**. *IEEE International Conference on Cybernetics and Society*, 163-165.
5.  **Global Alignment**: Brown, M., & Lowe, D. G. (2007). **Automatic Panoramic Image Stitching using Invariant Features**. *International Journal of Computer Vision (IJCV)*, 74(1), 59-73.
6.  **CLAHE (Preprocessing)**: Zuiderveld, K. (1994). **Contrast Limited Adaptive Histogram Equalization**. *Graphics Gems IV*, 474-485.
