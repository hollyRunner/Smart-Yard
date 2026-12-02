from datetime import datetime
import json
import re
import pika
from rapidocr_onnxruntime import RapidOCR

# Допустимые буквы в российских ГРЗ (кириллица)
RU_PLATE_CHARS = set("АВЕКМНОРСТУХ0123456789")
# Частая замена латиницы на кириллицу, если OCR вернул латинские буквы
LAT_TO_RU = str.maketrans({
    "A": "А", "B": "В", "E": "Е", "K": "К", "M": "М",
    "H": "Н", "O": "О", "P": "Р", "C": "С", "T": "Т",
    "Y": "У", "X": "Х",
})


def normalize_ru_plate(raw_text: str) -> str:
    cleaned = raw_text.upper().translate(LAT_TO_RU)
    cleaned = re.sub(r"[^АВЕКМНОРСТУХ0-9]", "", cleaned)
    return cleaned


def detect_vehicle_model(image_path: str) -> dict:
    # Задел под отдельную лёгкую ONNX-модель классификации авто
    # На этапе прототипа возвращаем структуру, которую сразу поймёт 1С
    return {
        "model": "не определена (требуется модель классификации)",
        "confidence": 0.0,
    }


engine = RapidOCR()
image_path = r"C:\plates\1.jpg"

result, _ = engine(image_path)
plates = []
if result:
    for _, text, score in result:
        norm = normalize_ru_plate(text)
        if len(norm) >= 6:
            plates.append({"plate": norm, "raw": text, "score": round(float(score), 2)})

vehicle_info = detect_vehicle_model(image_path)

payload = {
    "timestamp": datetime.now().isoformat(),
    "camera_id": "test_cam_1",
    "plates_detected": [p["plate"] for p in plates],
    "plates_details": plates,
    "vehicle_model": vehicle_info["model"],
    "vehicle_confidence": vehicle_info["confidence"],
    "image": image_path,
}

params = pika.ConnectionParameters(
    host="localhost",
    virtual_host="smartyard",
    credentials=pika.PlainCredentials("guest", "guest"),
)
connection = pika.BlockingConnection(params)
channel = connection.channel()
channel.queue_declare(queue="yard.plates", durable=True)
channel.basic_publish(
    exchange="",
    routing_key="yard.plates",
    body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    properties=pika.BasicProperties(delivery_mode=2),
)
connection.close()
print("Отправлено в RabbitMQ:", json.dumps(payload, ensure_ascii=False))