import cv2
import face_recognition
import pickle
import time
import numpy as np
import mediapipe as mp
from pathlib import Path

FOLDER_WAJAH = Path("wajah_pemilik")
FILE_ENCODING = FOLDER_WAJAH / "encoding.pkl"

_mp_fd = mp.solutions.face_detection

# Format: (nama_tampil, keterangan, yaw_range, pitch_range, wajib_landmark)
# yaw  > 0 = muka ke KANAN, yaw < 0 = muka ke KIRI
# pitch kecil = mendongak, pitch besar = menunduk
# wajib_landmark=False: boleh foto meski landmark tidak terbaca (pose jarak jauh)
PANDUAN_POSE = [
    ("Hadap lurus ke kamera",                   "Yaw 0°",    (-0.15,  0.15), None,           True),
    ("Putar kepala ke KIRI ~30°",               "Yaw -30°",  (-0.55, -0.12), None,           True),
    ("Putar kepala ke KANAN ~30°",              "Yaw +30°",  ( 0.12,  0.55), None,           True),
    ("Putar kepala ke KIRI ~45°",               "Yaw -45°",  (-1.50, -0.30), None,           True),
    ("Putar kepala ke KANAN ~45°",              "Yaw +45°",  ( 0.30,  1.50), None,           True),
    ("Sedikit MENUNDUK (~15° ke bawah)",        "Pitch ↓",   (-0.20,  0.20), "auto_low",    True),
    ("Sedikit MENDONGAK (~15° ke atas)",        "Pitch ↑",   (-0.20,  0.20), "auto_high",   True),
    ("Duduk, hadap lurus, jarak SEDANG (~1m)",  "Jarak ~1m", (-0.25,  0.25), None,           True),
    ("BERDIRI, hadap lurus, jarak normal",      "Berdiri",   (-0.25,  0.25), None,           False),
    ("Berdiri, jarak JAUH (~1.5-2m)",           "Jarak jauh",(-0.30,  0.30), None,           False),
]
JUMLAH_FOTO = len(PANDUAN_POSE)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _ke_rgb(frame):
    if frame.shape[2] == 4:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _mp_ke_lokasi(detections, h, w):
    hasil = []
    for det in detections:
        bb = det.location_data.relative_bounding_box
        top    = max(0, int(bb.ymin * h))
        right  = min(w, int((bb.xmin + bb.width) * w))
        bottom = min(h, int((bb.ymin + bb.height) * h))
        left   = max(0, int(bb.xmin * w))
        hasil.append((top, right, bottom, left))
    return hasil


def _hitung_yaw_pitch(landmarks):
    """
    Estimasi yaw & pitch dari 68-point face landmark.
    yaw > 0  → muka ke KANAN
    yaw < 0  → muka ke KIRI
    pitch lebih kecil → mendongak; pitch lebih besar → menunduk
    """
    le = np.mean(landmarks['left_eye'], axis=0)
    re = np.mean(landmarks['right_eye'], axis=0)
    nt = np.array(landmarks['nose_tip'][2])
    eye_mid = (le + re) / 2
    eye_dist = np.linalg.norm(re - le)
    if eye_dist < 8:
        return None, None
    yaw   = float((nt[0] - eye_mid[0]) / eye_dist)
    pitch = float((nt[1] - eye_mid[1]) / eye_dist)
    return yaw, pitch


def _cek_pose(yaw, pitch, yaw_range, pitch_range, pitch_naik=True):
    """
    pitch_naik=True  → pose butuh pitch NAIK (mendongak → pitch lebih tinggi dari frontal)
    pitch_naik=False → pose butuh pitch TURUN (menunduk → pitch lebih rendah dari frontal)
    """
    if yaw is None:
        return False, "Wajah terlalu kecil untuk cek pose"

    yaw_ok = yaw_range[0] <= yaw <= yaw_range[1]

    pitch_ok = True
    if pitch_range is not None and pitch is not None:
        pitch_ok = pitch_range[0] <= pitch <= pitch_range[1]

    if not yaw_ok:
        hint = ("→ Putar lebih ke KANAN" if yaw < yaw_range[0]
                else "← Putar lebih ke KIRI")
    elif not pitch_ok and pitch_range is not None:
        if pitch_naik:  # mendongak: butuh pitch lebih tinggi
            hint = ("↑ Angkat kepala lebih (mendongak)" if pitch < pitch_range[0]
                    else "↓ Turunkan kepala sedikit")
        else:           # menunduk: butuh pitch lebih rendah
            hint = ("↓ Tundukkan kepala lebih" if pitch > pitch_range[1]
                    else "↑ Angkat kepala sedikit (terlalu tunduk)")
    else:
        hint = ""

    return yaw_ok and pitch_ok, hint


# ─── Gauge drawing ────────────────────────────────────────────────────────────

def _gambar_gauge_yaw(frame, yaw, yaw_range):
    h, w = frame.shape[:2]
    bx, by = w // 2 - 120, h - 62
    bw, bh = 240, 14
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (50, 50, 50), -1)

    def to_px(v): return int((v + 1.2) / 2.4 * bw) + bx
    zx1 = max(bx, to_px(yaw_range[0]))
    zx2 = min(bx + bw, to_px(yaw_range[1]))
    if zx2 > zx1:
        cv2.rectangle(frame, (zx1, by), (zx2, by + bh), (0, 160, 0), -1)

    cx = to_px(0)
    cv2.line(frame, (cx, by - 2), (cx, by + bh + 2), (100, 100, 100), 1)

    if yaw is not None:
        px = max(bx, min(bx + bw, to_px(yaw)))
        cv2.line(frame, (px, by - 5), (px, by + bh + 5), (255, 255, 255), 2)

    cv2.putText(frame, "KIRI", (bx - 32, by + 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 140, 140), 1)
    cv2.putText(frame, "KANAN", (bx + bw + 4, by + 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 140, 140), 1)


def _gambar_gauge_pitch(frame, pitch, pitch_range):
    h, w = frame.shape[:2]
    gx, gy = w - 28, h // 2 - 70
    gw, gh = 12, 140
    cv2.rectangle(frame, (gx, gy), (gx + gw, gy + gh), (50, 50, 50), -1)

    def to_py(v): return int((1.5 - v) / 3.0 * gh) + gy
    if pitch_range is not None:
        zy1 = max(gy, min(gy + gh, to_py(pitch_range[1])))
        zy2 = max(gy, min(gy + gh, to_py(pitch_range[0])))
        if zy2 > zy1:
            cv2.rectangle(frame, (gx, zy1), (gx + gw, zy2), (0, 160, 0), -1)

    if pitch is not None:
        py = max(gy, min(gy + gh, to_py(pitch)))
        cv2.line(frame, (gx - 4, py), (gx + gw + 4, py), (255, 255, 255), 2)

    cv2.putText(frame, "^", (gx + 2, gy - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 140, 140), 1)
    cv2.putText(frame, "v", (gx + 2, gy + gh + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 140, 140), 1)


# ─── Main ─────────────────────────────────────────────────────────────────────

def daftarkan_wajah():
    FOLDER_WAJAH.mkdir(exist_ok=True)

    kamera = cv2.VideoCapture(0)
    if not kamera.isOpened():
        print("ERROR: Tidak dapat membuka kamera!")
        return False

    detektor_mp = _mp_fd.FaceDetection(model_selection=1, min_detection_confidence=0.4)

    print("=" * 52)
    print("  REGISTRASI WAJAH PEMILIK - Privacy Guard")
    print("=" * 52)
    print(f"Ikuti panduan pose yang muncul di layar ({JUMLAH_FOTO} foto).")
    print("Bar hijau = target zona. Garis putih = posisi kepala kamu.")
    print("Sejajarkan garis putih ke zona hijau, lalu tekan SPASI.\n")

    encoding_list = []
    pesan_sementara = ""
    pesan_timer = 0.0
    frontal_pitch = None  # diisi setelah foto pertama untuk range adaptif

    while True:
        ret, frame = kamera.read()
        if not ret:
            print("ERROR: Gagal membaca frame dari kamera.")
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        frame_rgb = _ke_rgb(frame)

        hasil_mp = detektor_mp.process(frame_rgb)
        lokasi_wajah = (_mp_ke_lokasi(hasil_mp.detections, h, w)
                        if hasil_mp.detections else [])

        idx = len(encoding_list)
        nama_pose, ket_pose, yaw_range, pitch_range_raw, wajib_lm = PANDUAN_POSE[idx]

        # Hitung range pitch: pisahkan validasi (blokir SPASI) vs gauge (panduan visual)
        DELTA = 0.12
        if pitch_range_raw == "auto_low":
            pitch_range_gauge    = (0.0, frontal_pitch - DELTA) if frontal_pitch else None
            pitch_range_validasi = pitch_range_gauge   # menunduk: validasi aktif
            pitch_naik = False
        elif pitch_range_raw == "auto_high":
            pitch_range_gauge    = (frontal_pitch + DELTA, 3.0) if frontal_pitch else None
            pitch_range_validasi = None   # mendongak: gauge tampil tapi TIDAK memblokir
            pitch_naik = True
        else:
            pitch_range_gauge    = pitch_range_raw
            pitch_range_validasi = pitch_range_raw
            pitch_naik = True

        pitch_range = pitch_range_validasi  # dipakai _cek_pose

        yaw, pitch = None, None
        pose_valid = False
        hint = ""

        if lokasi_wajah:
            landmarks_list = face_recognition.face_landmarks(frame_rgb, lokasi_wajah)
            if landmarks_list:
                yaw, pitch = _hitung_yaw_pitch(landmarks_list[0])
                pose_valid, hint = _cek_pose(yaw, pitch, yaw_range, pitch_range, pitch_naik)
            elif not wajib_lm:
                pose_valid = True

        # Kotak wajah
        for (atas, kanan, bawah, kiri) in lokasi_wajah:
            warna_k = (0, 220, 0) if pose_valid else (0, 140, 255)
            cv2.rectangle(frame, (kiri, atas), (kanan, bawah), warna_k, 2)

        # Panel atas
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 78), (15, 15, 40), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, f"Foto {idx+1}/{JUMLAH_FOTO}  [{ket_pose}]",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2)
        cv2.putText(frame, nama_pose,
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 0), 2)

        _gambar_gauge_yaw(frame, yaw, yaw_range)
        if pitch_range_gauge is not None:
            _gambar_gauge_pitch(frame, pitch, pitch_range_gauge)

        # Panel bawah
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (0, h - 85), (w, h), (10, 10, 30), -1)
        cv2.addWeighted(overlay2, 0.65, frame, 0.35, 0, frame)

        if not lokasi_wajah:
            fb_txt, fb_color = "Tidak ada wajah terdeteksi...", (0, 80, 220)
        elif pose_valid:
            fb_txt, fb_color = "Pose BENAR ✓  Tekan SPASI untuk foto", (0, 220, 100)
        elif yaw is None and not wajib_lm:
            fb_txt, fb_color = "Wajah terdeteksi - Tekan SPASI", (0, 220, 100)
        elif yaw is None:
            fb_txt, fb_color = "Terlalu jauh - dekat ke kamera dulu", (0, 80, 220)
        else:
            fb_txt, fb_color = hint or "Sesuaikan pose", (0, 120, 255)

        cv2.putText(frame, fb_txt, (10, h - 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, fb_color, 2)

        # Debug nilai yaw/pitch (kecil di pojok)
        if yaw is not None:
            cv2.putText(frame, f"yaw={yaw:.2f} pitch={pitch:.2f}",
                        (10, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 120, 120), 1)

        # Pesan sementara / instruksi
        if pesan_sementara and time.time() < pesan_timer:
            cv2.putText(frame, pesan_sementara, (10, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 80, 220), 1)
        else:
            cv2.putText(frame, "SPASI = Ambil Foto  |  ESC = Keluar",
                        (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 160, 160), 1)

        cv2.imshow("Registrasi Wajah Pemilik", frame)
        tombol = cv2.waitKey(1) & 0xFF

        if tombol == 27:
            print("Registrasi dibatalkan.")
            break

        elif tombol == 32:
            if not lokasi_wajah:
                pesan_sementara = "[!] Tidak ada wajah terdeteksi"
                pesan_timer = time.time() + 2
                continue

            if not pose_valid:
                pesan_sementara = f"[!] {hint or 'Pose belum benar'}"
                pesan_timer = time.time() + 2
                print(f"  [!] Pose belum benar — {hint}")
                continue

            encodings = face_recognition.face_encodings(frame_rgb, lokasi_wajah[:1],
                                                        num_jitters=10)
            if not encodings:
                pesan_sementara = "[!] Gagal ambil encoding, coba lagi"
                pesan_timer = time.time() + 2
                continue

            encoding_list.append(encodings[0])
            # Simpan pitch frontal setelah foto pertama untuk range adaptif
            if len(encoding_list) == 1 and pitch is not None:
                frontal_pitch = pitch
                print(f"  [baseline] pitch frontal = {frontal_pitch:.3f}")
            path_foto = FOLDER_WAJAH / f"foto_{len(encoding_list)}.jpg"
            cv2.imwrite(str(path_foto), frame)
            print(f"  [{len(encoding_list)}/{JUMLAH_FOTO}] {nama_pose} ✓")

            if len(encoding_list) >= JUMLAH_FOTO:
                print(f"\nRegistrasi selesai! {JUMLAH_FOTO} foto berhasil diambil.")
                break

    kamera.release()
    cv2.destroyAllWindows()
    detektor_mp.close()

    if encoding_list:
        with open(FILE_ENCODING, "wb") as f:
            pickle.dump(encoding_list, f)
        print(f"Encoding disimpan ke: {FILE_ENCODING}")
        print("Sekarang jalankan main.py")
        return True

    print("Tidak ada encoding yang disimpan.")
    return False


if __name__ == "__main__":
    daftarkan_wajah()
