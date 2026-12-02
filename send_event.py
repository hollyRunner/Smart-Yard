from datetime import datetime
import json
import pika
from rapidocr_onnxruntime import RapidOCR

engine = RapidOCR()
result, _ = engine(r"C:\plates\654.png")
plates = [item[1] for item in result] if result else []

payload = {
    "timestamp": datetime.now().isoformat(),
    "camera_id": "test_cam_1",
    "plates_detected": plates,
    "image": r"C:\plates\2.jpg",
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
print("Отправлено в RabbitMQ:", payload)