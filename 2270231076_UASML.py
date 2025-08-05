##
from ultralytics import YOLO
import cv2
import os
from datetime import datetime
import pygame

## Load model 
model = YOLO('best.pt')

# Inisialisasi alarm
pygame.mixer.init()
pygame.mixer.music.load('notif.mp3')

# Folder simpan hasil deteksi
os.makedirs("deteksi_tersimpan", exist_ok=True)

## Jalankan webcam
cap = cv2.VideoCapture(1)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    ## Deteksi dengan YOLO
    results = model(frame)

    ## Visualisasi
    annotated_frame = results[0].plot()

    # Ambil nama kelas dari hasil deteksi
    names = model.names
    classes = results[0].boxes.cls.tolist()
    class_names = [names[int(cls)] for cls in classes]

    ## Jika 'person-with-knife' terdeteksi
    if 'person-with-knife' in class_names:
        now = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'deteksi_tersimpan/terdeteksi_{now}.jpg'

        # Simpan gambar jika belum disimpan untuk frame ini
        if not os.path.exists(filename):
            cv2.imwrite(filename, frame)
            print(f"TERDETEKSI: {filename}")

        # Mainkan alarm jika belum bunyi
        if not pygame.mixer.music.get_busy():
            pygame.mixer.music.play()

    ## Tampilkan
    cv2.imshow('Deteksi Pisau', annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
