from ultralytics import YOLO
import cv2

# Eğitilmiş modelin tam yolu
model = YOLO("C:/Users/Msi/Desktop/barrier_detection/runs/detect/train6/weights/best.pt")

# Video kaynağı
input_video = "C:/Users/Msi/Desktop/barrier_detection/road_video.mp4"

# Video yakalama
cap = cv2.VideoCapture(input_video)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO ile tahmin
    results = model.predict(frame, imgsz=640, conf=0.3)

    # Sonuçları frame üzerine çiz
    annotated_frame = results[0].plot()

    # Frame'i ekranda göster
    cv2.imshow("Barrier Detection - Live", annotated_frame)

    # Çıkmak için 'q' tuşuna bas
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Video izleme tamamlandı.")



