# Eye-Controlled Mouse System (Sistem Kontrol Mouse dengan Mata)

Proyek ini adalah sistem kontrol mouse berbasis visi komputer yang memungkinkan pengguna menggerakkan kursor dan melakukan klik menggunakan gerakan mata dan kedipan. Sistem ini menggunakan Convolutional Neural Network (CNN) untuk mendeteksi arah pandangan dan Eye Aspect Ratio (EAR) untuk mendeteksi kedipan.

## 📋 Fitur Utama

*   **Kontrol Kursor Real-time:** Menggerakkan kursor mouse sesuai arah pandangan mata (Atas, Bawah, Kiri, Kanan, Tengah).
*   **Klik Mouse:**
    *   Kedipan Mata Kiri = Klik Kiri
    *   Kedipan Mata Kanan = Klik Kanan
*   **Deep Learning:** Menggunakan model CNN kustom yang dilatih dengan dataset mata.
*   **Fail-safe:** Fitur keamanan untuk membatalkan kontrol jika mouse digerakkan ke sudut layar secara paksa.

## ⚙️ Persyaratan Sistem

*   **OS:** Windows / Linux / macOS
*   **Python:** Versi 3.7 - 3.10 (Disarankan)
*   **Hardware:** Webcam yang berfungsi dengan baik.

## 📦 Instalasi

1.  **Siapkan Environment Python**
    Disarankan menggunakan virtual environment (venv atau conda).

2.  **Install Dependencies**
    Jalankan perintah berikut di terminal untuk menginstal pustaka yang diperlukan:
    ```bash
    pip install -r requirements.txt
    ```
    *Catatan: Instalasi `dlib` mungkin memerlukan CMake dan Visual Studio Build Tools (C++) di Windows.*

3.  **Download File Pendukung**
    Pastikan file `shape_predictor_68_face_landmarks.dat` sudah ada di dalam folder proyek. Jika belum, unduh dari [situs resmi dlib](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2) dan ekstrak.

## 🚀 Cara Penggunaan

Sistem ini terdiri dari 3 tahap utama: Persiapan Data, Pelatihan Model, dan Menjalankan Program.

### Tahap 1: Persiapan Data (Opsional jika sudah ada dataset)
Jika Anda ingin melatih model dengan data mata Anda sendiri:
1.  Siapkan foto wajah Anda melihat ke 5 arah berbeda sebanyak mungkin.
2.  Masukkan foto ke dalam folder `dataset_raw/` sesuai kategorinya:
    *   `dataset_raw/atas/`
    *   `dataset_raw/bawah/`
    *   `dataset_raw/kanan/`
    *   `dataset_raw/kiri/`
    *   `dataset_raw/tengah/`
3.  Jalankan script preprocessing:
    ```bash
    python 01_prepare_data.py
    ```
    Script ini akan mendeteksi mata, memotong (crop), melakukan augmentasi data, dan menyimpannya di folder `dataset_ready/`.

### Tahap 2: Pelatihan Model (Training)
Setelah data siap di `dataset_ready/`, latih model CNN:
```bash
python 02_train_model.py
```
*   Proses ini akan menghasilkan file model bernama `my_eye_model.h5`.
*   Akurasi pelatihan akan ditampilkan di terminal.

### Tahap 3: Menjalankan Mouse Kontrol
Pastikan webcam terhubung, lalu jalankan:
```bash
python 03_run_mouse.py
```

**Kontrol:**
*   **Gerakkan Kursor:** Lihat ke arah yang diinginkan.
*   **Klik Kiri:** Kedipkan mata kiri (tahan sebentar jika perlu).
*   **Klik Kanan:** Kedipkan mata kanan.
*   **Keluar:** Tekan tombol `q` pada keyboard saat jendela kamera aktif.

## 🔧 Troubleshooting

**1. Kamera tidak terdeteksi / Layar Hitam**
Jika program berjalan tapi layar kamera hitam atau error, coba ganti index kamera:
```bash
python 03_run_mouse.py --camera-index 0
# atau
python 03_run_mouse.py --camera-index 1
```

**2. Model tidak ditemukan**
Pastikan Anda sudah menjalankan `02_train_model.py` dan file `my_eye_model.h5` terbentuk.

**3. Deteksi mata tidak akurat**
*   Pastikan pencahayaan ruangan cukup terang (wajah terlihat jelas).
*   Jangan memakai kacamata dengan bingkai tebal atau reflektif jika memungkinkan.
*   Latih ulang model dengan lebih banyak variasi foto mata Anda sendiri.

**4. Error saat install dlib**
Jika gagal menginstall dlib via pip, coba install versi pre-compiled wheel (.whl) yang sesuai dengan versi Python Anda, atau install "Desktop development with C++" melalui Visual Studio Installer.

## 📂 Struktur Folder
```
.
├── 01_prepare_data.py      # Script preprocessing data
├── 02_train_model.py       # Script training CNN
├── 03_run_mouse.py         # Script utama mouse control
├── my_eye_model.h5         # File model hasil training
├── requirements.txt        # Daftar library
├── shape_predictor_...     # Model landmark wajah dlib
├── dataset_raw/            # Folder foto mentah (input user)
└── dataset_ready/          # Folder foto hasil crop (untuk training)
```
