import cv2
import os
import uuid
import time
import json
import numpy as np
from datetime import datetime, timezone
from mtcnn import MTCNN
import sounddevice as sd
import soundfile as sf
import sqlite3

from preprocess import extract_mfcc  # your MFCC function

# ---------------------------
# 1️⃣ Setup folders and DB
# ---------------------------
os.makedirs("blobs/frames", exist_ok=True)
os.makedirs("blobs/audio", exist_ok=True)
os.makedirs("blobs/audio_features", exist_ok=True)

conn = sqlite3.connect("data.db", check_same_thread=False)
c = conn.cursor()
c.execute('''CREATE TABLE IF NOT EXISTS samples
(id TEXT PRIMARY KEY, timestamp TEXT, face_path TEXT, audio_path TEXT, mfcc_path TEXT, pred TEXT)''')
conn.commit()

# ---------------------------
# 2️⃣ Initialize face detector
# ---------------------------
detector = MTCNN()

# ---------------------------
# 3️⃣ Dummy prediction function
# ---------------------------
def dummy_visual_predict(face_image):
    """Replace with your real model later."""
    return np.random.choice(['happy','sad','angry','neutral'])

# ---------------------------
# 4️⃣ Audio recording function
# ---------------------------
def record_audio(seconds=2, fs=16000):
    """Record audio from default mic."""
    rec = sd.rec(int(seconds*fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()
    return rec.flatten(), fs

# ---------------------------
# 5️⃣ Start webcam capture
# ---------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # Detect faces
        faces = detector.detect_faces(frame)
        if faces:
            f = faces[0]  # take first face
            x, y, w, h = f['box']
            x, y = max(0,x), max(0,y)
            # Ensure face crop has valid dimensions
            if w > 0 and h > 0:
                face_crop = frame[y:y+h, x:x+w]
            else:
                continue  # Skip invalid face detections

            # ---------------------------
            # 6️⃣ Save face crop
            # ---------------------------
            sid = str(uuid.uuid4())
            face_fname = f"blobs/frames/{sid}.jpg"
            cv2.imwrite(face_fname, face_crop)

            # ---------------------------
            # 7️⃣ Record audio
            # ---------------------------
            audio, fs = record_audio(seconds=2)
            audio_fname = f"blobs/audio/{sid}.wav"
            sf.write(audio_fname, audio, fs)

            # ---------------------------
            # 8️⃣ Extract MFCC features
            # ---------------------------
            mfcc_features = extract_mfcc(audio_fname)
            mfcc_fname = f"blobs/audio_features/{sid}.npy"
            np.save(mfcc_fname, mfcc_features)

            # ---------------------------
            # 9️⃣ Run dummy prediction
            # ---------------------------
            pred = dummy_visual_predict(face_crop)

            # ---------------------------
            # 🔟 Save metadata to DB
            # ---------------------------
            c.execute(
                "INSERT INTO samples VALUES (?,?,?,?,?,?)",
                (sid, datetime.now(timezone.utc).isoformat(), face_fname, audio_fname, mfcc_fname, pred)
            )
            conn.commit()

            print(f"Stored sample {sid} | Pred: {pred}")

        # optional: show live frame
        cv2.imshow("Webcam", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        time.sleep(0.2)

except KeyboardInterrupt:
    print("Stopping capture...")

finally:
    cap.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass  # Ignore if GUI not supported on this platform
    conn.close()
