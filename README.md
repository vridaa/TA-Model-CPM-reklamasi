# Prediksi Keberhasilan Reklamasi Lahan (ANN)

Proyek ini bertujuan untuk memprediksi status keberhasilan reklamasi lahan (area pasca tambang) menggunakan data deret waktu (*time-series*) dari citra satelit Sentinel-2. Model menggunakan Jaringan Saraf Tiruan (*Artificial Neural Network*) untuk mengklasifikasikan pertumbuhan vegetasi ke dalam 4 kategori status berdasarkan tren indeks vegetasi.

## 🚀 Gambaran Umum

Model ini mengintegrasikan data spasial (GIS) dengan teknik pengindraan jauh. Kami mengekstraksi nilai **NDVI** dan **SAVI** dari citra Sentinel-2 secara kuartalan dan menghitung fitur statistik tren (Mean, Std Dev, Delta) untuk memprediksi hasil akhir dari upaya penanaman di area reklamasi secara otomatis.

## 📊 Dataset & Fitur

Dataset dibangun melalui integrasi file Shapefile area reklamasi dengan citra Sentinel-2. Fitur input (12 fitur) yang digunakan meliputi:

- **Indeks Vegetasi (NDVI)**: Nilai kuartal saat ini ($t$) hingga 3 kuartal sebelumnya ($t-1, t-2, t-3$).
- **Statistik Tren**:
  - `ndvi_mean`: Rata-rata NDVI satu tahun terakhir.
  - `ndvi_std`: Standar deviasi NDVI (stabilitas pertumbuhan).
  - `delta_year`: Selisih NDVI tahunan ($t$ vs $t-3$).
  - `delta_last`: Selisih NDVI antar kuartal ($t$ vs $t-1$).
- **Indeks SAVI**: *Soil Adjusted Vegetation Index* untuk meminimalkan gangguan pantulan tanah pada area jarang vegetasi.
- **Konteks Waktu**:
  - `umur_tanam_bulan`: Usia tanaman sejak tanggal penanaman hingga evaluasi.
  - `sin_month` & `cos_month`: Transformasi siklikal bulan untuk menangkap pola musim.

### Klasifikasi Output:
| Label | Status | Deskripsi |
|-------|--------|-----------|
| 0 | Gagal | Vegetasi mati/menurun drastis (future NDVI < 0.2) |
| 1 | Stagnan | Tidak ada pertumbuhan signifikan |
| 2 | Berkembang | Menunjukkan tren pertumbuhan positif (Kenaikan > 0.02) |
| 3 | Berhasil | Area telah mencapai kerapatan hutan (NDVI $\ge$ 0.7) |

## 🏗️ Arsitektur Model

Model dibangun menggunakan `TensorFlow/Keras` dengan struktur **Sequential MLP**:

1. **Input Layer**: 12 Neuron.
2. **Hidden Layer 1**: 128 Neuron, aktivasi `ReLU`, Dropout 0.2.
3. **Hidden Layer 2**: 64 Neuron, aktivasi `ReLU`, Dropout 0.2.
4. **Hidden Layer 3**: 32 Neuron, aktivasi `ReLU`.
5. **Output Layer**: 4 Neuron, aktivasi `Softmax`.

### Konfigurasi Pelatihan:
- **Optimizer**: Adam (Learning Rate: 0.0005).
- **Loss Function**: `sparse_categorical_crossentropy`.
- **Metode**: Class Weighting (Balanced) untuk menangani ketidakseimbangan data.
- **Callback**: Early Stopping (patience: 25) untuk mencegah *overfitting*.

## 🛠️ Alur Kerja (Workflow)

1. **Preprocessing (`preprocessing.ipynb`)**:
   - Membaca Shapefile (.shp) dan Citra Sentinel-2 (.tif).
   - *Reprojection* CRS ke EPSG:4326 agar selaras.
   - Ekstraksi nilai piksel berdasarkan geometri poligon reklamasi.
   - *Feature Engineering* untuk menghasilkan statistik deret waktu.
2. **Modeling (`model.ipynb`)**:
   - Pembersihan data dan pemisahan data *train-val-test*.
   - Normalisasi fitur menggunakan `StandardScaler`.
   - Pelatihan model ANN dengan penanganan *imbalanced data*.
   - Evaluasi menggunakan *Confusion Matrix* dan *Classification Report*.

## 📈 Hasil Evaluasi
Model mencapai akurasi keseluruhan sekitar **71%**. Model memiliki sensitivitas tinggi dalam mendeteksi kelas "Gagal" (*Recall* 0.82) dan performa sangat stabil pada kelas "Berhasil" (*F1-score* 0.84).

## 📁 Persyaratan Sistem
Instalasi pustaka yang diperlukan:
```bash
pip install -r requirements.txt
