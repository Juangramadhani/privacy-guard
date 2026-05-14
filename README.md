# Privacy Guard

Aplikasi desktop Python untuk mendeteksi dan merekam pengintip layar laptop secara otomatis menggunakan webcam dan pengenalan wajah.

## Cara Kerja

1. Pemilik laptop mendaftarkan wajahnya melalui proses registrasi 10 pose
2. Aplikasi berjalan di background dan terus memantau via webcam
3. Jika terdeteksi wajah asing (bukan pemilik) selama lebih dari 5 detik:
   - Muncul "Cermin Malu" — layar fullscreen dengan live feed dan border merah berdenyut
   - Foto bukti tersimpan otomatis ke folder `bukti/` beserta log waktu kejadian

## Fitur

- **Registrasi 10 pose** — frontal, yaw ±30°, yaw ±45°, menunduk, mendongak, duduk ~1m, berdiri, berdiri jauh ~1.5-2m
- **Deteksi real-time** — MediaPipe FaceDetection dengan jangkauan hingga ~5 meter
- **Pengenalan wajah** — face_recognition (dlib) dengan majority voting untuk akurasi tinggi
- **Cermin Malu** — jendela fullscreen topmost yang tampil ke wajah pengintip
- **Rekam otomatis** — hingga 5 foto per insiden dengan interval 3 detik + log kejadian
- **Shortcut keyboard** — `Ctrl+Shift+P` untuk toggle aktif/nonaktif

## Teknologi

- **Python 3.10** (via Anaconda)
- **MediaPipe** — deteksi wajah real-time
- **face_recognition** (dlib) — pengenalan & verifikasi identitas wajah
- **OpenCV** — akses webcam dan pemrosesan frame
- **Tkinter** — GUI desktop

## Instalasi

> Direkomendasikan menggunakan Anaconda untuk menghindari konflik dependensi.

### 1. Buat conda environment

```bash
conda create -n privacy-guard python=3.10
conda activate privacy-guard
```

### 2. Install dlib via conda-forge

```bash
conda install -c conda-forge dlib=19.24.2
```

### 3. Install dependensi Python

```bash
pip install -r requirements.txt
```

### 4. Jalankan aplikasi

```bash
conda run -n privacy-guard python main.py
```

## Catatan Versi Penting

| Package | Versi | Alasan |
|---|---|---|
| Python | 3.10 | Kompatibilitas dlib |
| dlib | 19.24.2 | Via conda-forge |
| numpy | 1.26.x | dlib tidak kompatibel numpy 2.x |
| mediapipe | 0.10.9 | Versi lebih baru butuh numpy >= 2 (konflik) |
| setuptools | 69.5.1 | pkg_resources hilang di versi >= 70 |

## Struktur Project

```
privacy-guard/
├── main.py           # GUI utama (Tkinter) + logika deteksi
├── registrasi.py     # Proses registrasi wajah pemilik (10 pose)
├── detector.py       # Deteksi & pengenalan wajah (MediaPipe + face_recognition)
├── requirements.txt  # Daftar dependensi pip
├── wajah_pemilik/    # Foto & encoding wajah pemilik (tidak diupload — data pribadi)
└── bukti/            # Foto & log pengintip (tidak diupload — data sensitif)
```

## Privasi & Keamanan

- Folder `wajah_pemilik/` dan `bukti/` di-exclude dari repository (lihat `.gitignore`)
- Semua data wajah dan foto bukti tersimpan **hanya di perangkat lokal**
- Tidak ada data yang dikirim ke server manapun

## Lisensi

MIT License — bebas digunakan dan dimodifikasi.
