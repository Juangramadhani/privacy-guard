import cv2
import face_recognition
import numpy as np
import pickle
import time
import mediapipe as mp
from pathlib import Path

FILE_ENCODING = Path("wajah_pemilik/encoding.pkl")
AMBANG_DETIK = 5.0
TOLERANSI    = 0.46   # jarak L2 max — lebih ketat dari default 0.60
RASIO_COCOK  = 0.50   # minimal 50% encoding harus cocok → kurangi false positive

_mp_fd = mp.solutions.face_detection


def _mp_ke_lokasi(detections, h, w):
    """Konversi output MediaPipe ke format face_recognition: (top,right,bottom,left)."""
    hasil = []
    for det in detections:
        bb = det.location_data.relative_bounding_box
        top    = max(0, int(bb.ymin * h))
        right  = min(w, int((bb.xmin + bb.width) * w))
        bottom = min(h, int((bb.ymin + bb.height) * h))
        left   = max(0, int(bb.xmin * w))
        hasil.append((top, right, bottom, left))
    return hasil


class DetektorPengintip:
    def __init__(self):
        self.encoding_pemilik = []
        self._waktu_mulai_pengintip = None
        self._sudah_alert = False
        self._kotak_cache = []
        # model_selection=1: jarak hingga ~5m (vs 0 = selfie ~2m)
        self._mp = _mp_fd.FaceDetection(model_selection=1, min_detection_confidence=0.4)
        self._muat_encoding()

    def _muat_encoding(self):
        if not FILE_ENCODING.exists():
            raise FileNotFoundError(
                "File encoding tidak ditemukan!\n"
                "Jalankan 'python registrasi.py' terlebih dahulu."
            )
        with open(FILE_ENCODING, "rb") as f:
            self.encoding_pemilik = pickle.load(f)
        print(f"[Detektor] {len(self.encoding_pemilik)} encoding pemilik dimuat.")

    def _adalah_pemilik(self, encoding_wajah) -> bool:
        jarak = face_recognition.face_distance(self.encoding_pemilik, encoding_wajah)
        cocok = np.sum(jarak < TOLERANSI)
        return (cocok / len(jarak)) >= RASIO_COCOK

    def _gambar_kotak(self, frame, kotak_list):
        for (kiri, atas, kanan, bawah, label, warna) in kotak_list:
            cv2.rectangle(frame, (kiri, atas), (kanan, bawah), warna, 2)
            cv2.rectangle(frame, (kiri, bawah - 28), (kanan, bawah), warna, cv2.FILLED)
            cv2.putText(frame, label, (kiri + 5, bawah - 8),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

    def gambar_cache(self, frame):
        self._gambar_kotak(frame, self._kotak_cache)
        return frame

    def proses_frame(self, frame):
        h, w = frame.shape[:2]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        hasil_mp = self._mp.process(frame_rgb)
        if hasil_mp.detections:
            lokasi_wajah = _mp_ke_lokasi(hasil_mp.detections, h, w)
        else:
            lokasi_wajah = []

        encoding_wajah = face_recognition.face_encodings(frame_rgb, lokasi_wajah)

        ada_pengintip = False
        kotak_baru = []

        for (atas, kanan, bawah, kiri), encoding in zip(lokasi_wajah, encoding_wajah):
            if self._adalah_pemilik(encoding):
                warna, label = (0, 200, 0), "Pemilik"
            else:
                warna, label = (0, 0, 220), "PENGINTIP!"
                ada_pengintip = True
            kotak_baru.append((kiri, atas, kanan, bawah, label, warna))

        self._kotak_cache = kotak_baru
        self._gambar_kotak(frame, kotak_baru)

        trigger_alert = False
        durasi = 0.0

        if ada_pengintip:
            if self._waktu_mulai_pengintip is None:
                self._waktu_mulai_pengintip = time.time()
                self._sudah_alert = False
            durasi = time.time() - self._waktu_mulai_pengintip
            if durasi >= AMBANG_DETIK and not self._sudah_alert:
                trigger_alert = True
                self._sudah_alert = True
        else:
            self._waktu_mulai_pengintip = None
            self._sudah_alert = False

        return frame, durasi, trigger_alert

    def reset(self):
        self._waktu_mulai_pengintip = None
        self._sudah_alert = False
        self._kotak_cache = []
