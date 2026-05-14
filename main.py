import tkinter as tk
from tkinter import messagebox
import cv2
import threading
import time
import numpy as np
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageTk
from detector import DetektorPengintip

LEBAR_PREVIEW = 620
TINGGI_PREVIEW = 360
FOLDER_BUKTI   = Path("bukti")
MAX_FOTO_SESI  = 5     # max foto per insiden
INTERVAL_FOTO  = 3.0   # detik antar foto otomatis


class PrivacyGuardApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Privacy Guard")
        self.root.geometry("660x520")
        self.root.configure(bg="#1a1a2e")
        self.root.resizable(False, False)

        self.aktif = False
        self.kamera = None
        self.thread_deteksi = None
        self.detektor = None
        self._foto_preview = None

        # Fase 2 — Cermin Malu
        self.cermin_aktif = False
        self.cermin_window = None
        self._cermin_label = None
        self._cermin_foto = None

        # Fase 3 — Bukti
        self._sesi_ts = None          # timestamp awal insiden aktif
        self._foto_count_sesi = 0
        self._waktu_foto_terakhir = 0.0
        self._flash_timer = 0.0       # efek flash saat foto diambil

        self._bangun_gui()
        self._muat_detektor()

        self.root.bind("<Control-Shift-P>", lambda _: self._toggle())
        self.root.protocol("WM_DELETE_WINDOW", self._keluar)

    # ------------------------------------------------------------------ GUI --

    def _bangun_gui(self):
        tk.Label(
            self.root, text="PRIVACY GUARD",
            font=("Segoe UI", 18, "bold"), fg="#e94560", bg="#1a1a2e"
        ).pack(pady=(15, 2))

        tk.Label(
            self.root, text="Perlindungan Layar dari Pengintip",
            font=("Segoe UI", 10), fg="#a8a8b3", bg="#1a1a2e"
        ).pack()

        self.label_preview = tk.Label(
            self.root, bg="#0f3460",
            text="[ Kamera Tidak Aktif ]",
            font=("Segoe UI", 12), fg="#a8a8b3",
            width=LEBAR_PREVIEW, height=TINGGI_PREVIEW
        )
        self.label_preview.pack(pady=10, padx=20)

        frame_kontrol = tk.Frame(self.root, bg="#1a1a2e")
        frame_kontrol.pack(pady=4)

        self.tombol_toggle = tk.Button(
            frame_kontrol,
            text="▶  AKTIFKAN",
            font=("Segoe UI", 12, "bold"),
            bg="#16213e", fg="#00b4d8",
            activebackground="#0f3460", activeforeground="#ffffff",
            width=18, height=2,
            relief="flat", cursor="hand2",
            command=self._toggle
        )
        self.tombol_toggle.pack(side="left", padx=10)

        tk.Label(
            frame_kontrol, text="Shortcut: Ctrl+Shift+P",
            font=("Segoe UI", 9), fg="#a8a8b3", bg="#1a1a2e"
        ).pack(side="left", padx=8)

        self.label_status = tk.Label(
            self.root, text="● Status: Nonaktif",
            font=("Segoe UI", 10), fg="#a8a8b3",
            bg="#16213e", anchor="w", padx=15
        )
        self.label_status.pack(fill="x", padx=20, pady=(4, 0))

        self.label_timer = tk.Label(
            self.root, text="",
            font=("Segoe UI", 10, "bold"), fg="#e94560", bg="#1a1a2e"
        )
        self.label_timer.pack()

    # --------------------------------------------------------- Inisialisasi --

    def _muat_detektor(self):
        try:
            self.detektor = DetektorPengintip()
            self._set_status("● Status: Siap — tekan Aktifkan untuk mulai", "#a8a8b3")
        except FileNotFoundError:
            messagebox.showerror(
                "Registrasi Diperlukan",
                "Wajah pemilik belum terdaftar!\n\n"
                "Jalankan terlebih dahulu:\n"
                "  python registrasi.py\n\n"
                "kemudian restart aplikasi ini."
            )
            self.tombol_toggle.config(state="disabled")

    # ------------------------------------------------------------ Monitoring --

    def _toggle(self):
        if self.aktif:
            self._hentikan()
        else:
            self._mulai()

    def _mulai(self):
        self.kamera = cv2.VideoCapture(0)
        if not self.kamera.isOpened():
            messagebox.showerror("Error Kamera", "Tidak dapat membuka kamera!")
            return

        self.aktif = True
        self.detektor.reset()
        self.tombol_toggle.config(text="⏹  NONAKTIFKAN", fg="#e94560")
        self._set_status("● Status: AKTIF — Memantau...", "#00c896")

        self.thread_deteksi = threading.Thread(target=self._loop_deteksi, daemon=True)
        self.thread_deteksi.start()

    def _hentikan(self):
        self.aktif = False
        if self.kamera:
            self.kamera.release()
            self.kamera = None

        self.root.after(0, self._tutup_cermin)
        self.tombol_toggle.config(text="▶  AKTIFKAN", fg="#00b4d8")
        self._set_status("● Status: Nonaktif", "#a8a8b3")
        self.label_timer.config(text="")
        self.label_preview.config(image="", text="[ Kamera Tidak Aktif ]")

    # ─── Fase 2: Cermin Malu ─────────────────────────────────────────────────

    def _buka_cermin(self):
        if self.cermin_aktif:
            return
        self.cermin_aktif = True

        win = tk.Toplevel(self.root)
        win.title("PENGINTIP TERDETEKSI")
        win.configure(bg="black")
        win.attributes("-fullscreen", True)
        win.attributes("-topmost", True)
        win.protocol("WM_DELETE_WINDOW", lambda: None)
        self.cermin_window = win

        self._cermin_label = tk.Label(win, bg="black")
        self._cermin_label.place(relx=0, rely=0, relwidth=1, relheight=1)

        tk.Label(
            win,
            text="⚠  KAMU SEDANG DIPANTAU  ⚠",
            font=("Segoe UI", 38, "bold"),
            fg="#e94560", bg="black"
        ).place(relx=0.5, rely=0.08, anchor="center")

        self._label_bukti_cermin = tk.Label(
            win, text="",
            font=("Segoe UI", 14, "bold"),
            fg="#ffcc00", bg="black"
        )
        self._label_bukti_cermin.place(relx=0.5, rely=0.93, anchor="center")

        self._set_status("● Status: ⚠ PENGINTIP TERKONFIRMASI!", "#e94560")

    def _tutup_cermin(self):
        if self.cermin_window:
            try:
                self.cermin_window.destroy()
            except Exception:
                pass
            self.cermin_window = None
            self._cermin_label = None

        # Tutup sesi bukti — tulis baris penutup ke log
        if self._sesi_ts is not None:
            self._log_akhir_insiden()
            self._sesi_ts = None
            self._foto_count_sesi = 0

        self.cermin_aktif = False

    def _update_cermin(self, frame):
        if not self.cermin_aktif or not self._cermin_label:
            return
        try:
            w = self.cermin_window.winfo_width()
            h = self.cermin_window.winfo_height()
        except Exception:
            return
        if w < 10 or h < 10:
            return

        frame_c = frame.copy()

        # Efek flash putih setelah foto diambil
        sisa_flash = self._flash_timer - time.time()
        if sisa_flash > 0:
            alpha = min(1.0, sisa_flash / 0.3)
            putih = np.full_like(frame_c, 255)
            cv2.addWeighted(putih, alpha * 0.5, frame_c, 1 - alpha * 0.5, 0, frame_c)

        # Border merah berdenyut
        pulse = int(abs(np.sin(time.time() * 3)) * 18) + 4
        cv2.rectangle(frame_c, (0, 0),
                      (frame_c.shape[1]-1, frame_c.shape[0]-1), (0, 0, 220), pulse)

        frame_resized = cv2.resize(frame_c, (w, h))
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        self._cermin_foto = ImageTk.PhotoImage(img)
        self._cermin_label.config(image=self._cermin_foto)

    # ─── Fase 3: Bukti ───────────────────────────────────────────────────────

    def _simpan_bukti(self, frame, durasi):
        """Dipanggil dari detection thread — I/O file aman di thread mana pun."""
        FOLDER_BUKTI.mkdir(exist_ok=True)
        now = datetime.now()

        # Mulai sesi baru
        if self._sesi_ts is None:
            self._sesi_ts = now.strftime("%Y%m%d_%H%M%S")
            self._foto_count_sesi = 0
            # Tulis header insiden ke log
            path_log = FOLDER_BUKTI / "log.txt"
            with open(path_log, "a", encoding="utf-8") as f:
                f.write(f"\n{'='*50}\n")
                f.write(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] INSIDEN TERDETEKSI\n")

        if self._foto_count_sesi >= MAX_FOTO_SESI:
            return
        if time.time() - self._waktu_foto_terakhir < INTERVAL_FOTO and self._foto_count_sesi > 0:
            return

        self._foto_count_sesi += 1
        self._waktu_foto_terakhir = time.time()
        self._flash_timer = time.time() + 0.35  # picu efek flash

        nama_foto = f"pengintip_{self._sesi_ts}_{self._foto_count_sesi}.jpg"
        path_foto = FOLDER_BUKTI / nama_foto
        cv2.imwrite(str(path_foto), frame)

        path_log = FOLDER_BUKTI / "log.txt"
        with open(path_log, "a", encoding="utf-8") as f:
            f.write(f"  Foto {self._foto_count_sesi}: {nama_foto}"
                    f" | {now.strftime('%H:%M:%S')} | durasi {durasi:.1f}s\n")

        print(f"  [Bukti] {nama_foto} tersimpan ({self._foto_count_sesi}/{MAX_FOTO_SESI})")
        n = self._foto_count_sesi
        self.root.after(0, self._set_status,
                        f"● Status: ⚠ Bukti {n}/{MAX_FOTO_SESI} tersimpan", "#e94560")
        self.root.after(0, self._update_label_bukti_cermin, n)

    def _update_label_bukti_cermin(self, n):
        try:
            if self._label_bukti_cermin:
                self._label_bukti_cermin.config(
                    text=f"📸  {n} foto bukti telah tersimpan"
                )
        except Exception:
            pass

    def _log_akhir_insiden(self):
        path_log = FOLDER_BUKTI / "log.txt"
        try:
            with open(path_log, "a", encoding="utf-8") as f:
                f.write(f"  Total foto tersimpan: {self._foto_count_sesi}\n")
                f.write(f"  Insiden selesai: {datetime.now().strftime('%H:%M:%S')}\n")
        except Exception:
            pass

    # --------------------------------------------------------- Loop Deteksi --

    def _loop_deteksi(self):
        counter = 0
        durasi_cache = 0.0

        while self.aktif:
            ret, frame = self.kamera.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            counter += 1

            if counter % 3 == 0:
                frame_anotasi, durasi_cache, trigger_alert = self.detektor.proses_frame(frame)

                if trigger_alert:
                    self.root.after(0, self._buka_cermin)
                    self._simpan_bukti(frame_anotasi.copy(), durasi_cache)  # foto pertama

            else:
                frame_anotasi = self.detektor.gambar_cache(frame)
                trigger_alert = False

            # Foto tambahan setiap INTERVAL_FOTO detik selama cermin aktif
            if (self.cermin_aktif
                    and self._foto_count_sesi < MAX_FOTO_SESI
                    and time.time() - self._waktu_foto_terakhir >= INTERVAL_FOTO):
                self._simpan_bukti(frame_anotasi.copy(), durasi_cache)

            # Auto-tutup cermin saat pengintip sudah pergi
            if self.cermin_aktif and durasi_cache == 0.0:
                self.root.after(0, self._tutup_cermin)
                self.root.after(0, self._set_status,
                                "● Status: AKTIF — Memantau...", "#00c896")

            if self.cermin_aktif:
                self.root.after(0, self._update_cermin, frame.copy())

            self.root.after(0, self._update_timer_ui, durasi_cache)
            self.root.after(0, self._update_preview, frame_anotasi.copy())

            time.sleep(0.03)

    # --------------------------------------------------------- Update UI ---

    def _update_preview(self, frame):
        frame_preview = cv2.resize(frame, (LEBAR_PREVIEW, TINGGI_PREVIEW))
        frame_rgb = cv2.cvtColor(frame_preview, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        self._foto_preview = ImageTk.PhotoImage(img)
        self.label_preview.config(image=self._foto_preview, text="")

    def _update_timer_ui(self, durasi):
        if durasi > 0:
            self.label_timer.config(
                text=f"⚠  Pengintip terdeteksi: {durasi:.1f}s / {5.0}s"
            )
        else:
            self.label_timer.config(text="")

    def _set_status(self, teks, warna="#a8a8b3"):
        self.label_status.config(text=teks, fg=warna)

    # --------------------------------------------------------------- Keluar --

    def _keluar(self):
        self._hentikan()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = PrivacyGuardApp(root)
    root.mainloop()
