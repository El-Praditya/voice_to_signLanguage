import os

os.environ["PATH"] = (
    r"D:\Ngoding\Python\Bahasa Isyarat\ffmpeg-8.1.2-essentials_build\bin"
    + os.pathsep
    + os.environ["PATH"]
)

import numpy as np
import threading
import glob
import cv2
import whisper
import sounddevice as sd
from scipy.io.wavfile import write

# =====================================
# KONFIGURASI
# =====================================

IMAGE_FOLDER = r"D:\Ngoding\Python\Bahasa Isyarat\Image"
SAMPLE_RATE = 16000
RECORD_SECONDS = 5

current_sign_image = None
sign_cache = {}

# BUG 1 FIX — Lock untuk proteksi akses current_sign_image antar thread
sign_lock = threading.Lock()

# =====================================
# CEK FOLDER GAMBAR
# =====================================

if not os.path.exists(IMAGE_FOLDER):
    print("Folder tidak ditemukan:", IMAGE_FOLDER)
    exit()
print("Folder gambar ditemukan.")

# =====================================
# LOAD WHISPER
# =====================================

print("Loading Whisper...")
try:
    model = whisper.load_model("base")
    print("Whisper siap.")
except Exception as e:
    print("Gagal load Whisper:", e)
    exit()

# =====================================
# PRELOAD GAMBAR KE RAM
# =====================================

def preload_signs():
    global sign_cache
    print("Loading gambar ke RAM...")
    for file in glob.glob(os.path.join(IMAGE_FOLDER, "*.*")):
        char = os.path.splitext(os.path.basename(file))[0].lower()
        img = cv2.imread(file)
        if img is not None:
            img = cv2.resize(img, (200, 200))
            sign_cache[char] = img
            print(f"Loaded: {char}")
    print(f"Selesai. {len(sign_cache)} gambar dimuat.")

# =====================================
# REKAM AUDIO
# =====================================

def record_audio():
    print("\n🎤 Mulai bicara...")
    recording = sd.rec(
        int(RECORD_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16"
    )
    sd.wait()

    # Trim bagian senyap di akhir
    audio_data = recording.flatten().astype(np.float32)
    threshold = 500  # sesuaikan kalau perlu
    non_silent = np.where(np.abs(audio_data) > threshold)[0]
    
    if len(non_silent) > 0:
        end_sample = min(non_silent[-1] + SAMPLE_RATE, len(audio_data))
        recording = recording[:end_sample]

    output_file = "temp.wav"
    write(output_file, SAMPLE_RATE, recording)
    return output_file

# =====================================
# TAMPILKAN ISYARAT
# =====================================

def show_signs(text):
    global current_sign_image

    text = text.lower()
    print("Teks:", text)

    for char in text:
        if char == " ":
            # BUG 2 FIX — waitKey() hanya boleh di main thread (webcam_preview),
            # ganti dengan time.sleep() agar aman dipanggil dari thread manapun
            import time
            time.sleep(0.3)
            continue

        if not char.isalnum():
            continue

        img = sign_cache.get(char)
        if img is None:
            print(f"Tidak ada gambar untuk: {char}")
            continue

        # BUG 1 FIX — tulis current_sign_image dengan lock
        with sign_lock:
            current_sign_image = img

        import time
        time.sleep(0.4)

    return True

# =====================================
# WEBCAM + OVERLAY ISYARAT
# =====================================

def webcam_preview():
    global current_sign_image

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    WINDOW_WIDTH = 1000
    WINDOW_HEIGHT = 720

    if not cap.isOpened():
        print("Webcam tidak ditemukan")
        return

    cv2.namedWindow("Bahasa Isyarat Real Time", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Bahasa Isyarat Real Time", WINDOW_WIDTH, WINDOW_HEIGHT)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame_height, frame_width = frame.shape[:2]

        # BUG 1 FIX — baca current_sign_image dengan lock
        with sign_lock:
            sign_snapshot = current_sign_image

        if sign_snapshot is not None:
            sign = cv2.resize(sign_snapshot, (200, 200))
            sh, sw = sign.shape[:2]
            x = frame_width - sw - 20
            y = frame_height - sh - 20
            if x >= 0 and y >= 0 and y + sh <= frame_height and x + sw <= frame_width:
                frame[y:y+sh, x:x+sw] = sign

        cv2.putText(frame, "Q = Quit", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Bahasa Isyarat Real Time", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            cap.release()
            cv2.destroyAllWindows()
            os._exit(0)

# =====================================
# INISIALISASI — urutan yang benar
# =====================================

# BUG 4 & 5 FIX — preload_signs() HARUS dipanggil dulu sebelum thread webcam start
preload_signs()

webcam_thread = threading.Thread(target=webcam_preview, daemon=True)
webcam_thread.start()

# =====================================
# LOOP UTAMA
# =====================================

while True:
    try:
        audio_file = record_audio()

        if not os.path.exists(audio_file):
            print("File audio tidak ditemukan.")
            continue

        print("Mulai transkripsi...")
        result = model.transcribe(audio_file, language="id")
        print("Transkripsi berhasil.")

        # BUG 3 FIX — hapus file sementara setelah transkripsi
        try:
            os.remove(audio_file)
        except Exception:
            pass

        text = result["text"].strip()
        if text == "":
            print("Tidak ada suara terdeteksi.")
            continue

        show_signs(text)

    except Exception:
        import traceback
        traceback.print_exc()

cv2.destroyAllWindows()