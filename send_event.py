from datetime import datetime
from pathlib import Path
import json
import re
import pika
from rapidocr_onnxruntime import RapidOCR

PLATES_DIR = Path(r"C:\plates")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# --- нормализация российских номеров ---
LETTERS = "АВЕКМНОРСТУХ"
LAT_TO_RU = str.maketrans({
    "A": "А", "B": "В", "E": "Е", "K": "К", "M": "М",
    "H": "Н", "O": "О", "P": "Р", "C": "С", "T": "Т",
    "Y": "У", "X": "Х",
})
DIG_TO_LET = {"0": "О", "8": "В", "4": "А"}
LET_TO_DIG = {"О": "0", "В": "8", "З": "3", "Б": "6", "Ч": "4"}


def fix_window(s):
    # шаблон: буква, 3 цифры, 2 буквы, регион (2-3 цифры)
    tpl = "LDDDLL" + "D" * (len(s) - 6)
    out = []
    for ch, t in zip(s, tpl):
        if t == "L":
            ch = DIG_TO_LET.get(ch, ch)
            if ch not in LETTERS:
                return None
        else:
            ch = LET_TO_DIG.get(ch, ch)
            if not ch.isdigit():
                return None
        out.append(ch)
    return "".join(out)


def find_plate(text):
    s = re.sub(r"[^A-Z0-9А-Я]", "", text.upper().translate(LAT_TO_RU))
    for i in range(len(s)):
        for n in (9, 8):
            if i + n <= len(s):
                fixed = fix_window(s[i:i + n])
                if fixed:
                    return fixed
    return None


def extract_plates(result):
    # result: [[box, text, score], ...]; box = 4 точки
    items = []
    for box, text, score in result:
        ys = [p[1] for p in box]
        items.append({
            "x": box[0][0],
            "cy": sum(ys) / 4,
            "h": max(ys) - min(ys),
            "text": text,
            "score": float(score),
        })

    candidates = [(it["text"], it["score"], it["text"]) for it in items]
    # склейка пар на одной строке (номер + регион), слева направо
    for a in items:
        for b in items:
            if a is b or a["x"] >= b["x"]:
                continue
            if abs(a["cy"] - b["cy"]) < max(a["h"], b["h"]):
                candidates.append((a["text"] + b["text"],
                                   min(a["score"], b["score"]),
                                   a["text"] + " + " + b["text"]))

    plates, seen = [], set()
    for text, score, raw in candidates:
        p = find_plate(text)
        if p and p not in seen:
            seen.add(p)
            plates.append({"plate": p, "raw": raw, "score": round(score, 2)})
    return plates


def detect_vehicle_model(image_path) -> dict:
    # Задел под отдельную лёгкую ONNX-модель классификации авто
    return {
        "model": "не определена (требуется модель классификации)",
        "confidence": 0.0,
    }


# --- список изображений в папке ---
images = sorted(
    p for p in PLATES_DIR.iterdir()
    if p.is_file() and p.suffix.lower() in EXTENSIONS
)
if not images:
    print("В папке нет изображений:", PLATES_DIR)
    raise SystemExit(1)
print(f"Найдено изображений: {len(images)}")

engine = RapidOCR()

params = pika.ConnectionParameters(
    host="localhost",
    virtual_host="smartyard",
    credentials=pika.PlainCredentials("guest", "guest"),
)
connection = pika.BlockingConnection(params)
channel = connection.channel()
channel.queue_declare(queue="yard.plates", durable=True)

for image_path in images:
    try:
        # читаем байты сами, чтобы не было проблем с кириллицей в пути
        result, _ = engine(image_path.read_bytes())
    except Exception as e:
        print(f"[ОШИБКА] {image_path.name}: {e}")
        continue

    plates = extract_plates(result) if result else []
    vehicle_info = detect_vehicle_model(image_path)

    payload = {
        "timestamp": datetime.now().isoformat(),
        "camera_id": "test_cam_1",
        "plates_detected": [p["plate"] for p in plates],
        "plates_details": plates,
        "vehicle_model": vehicle_info["model"],
        "vehicle_confidence": vehicle_info["confidence"],
        "image": str(image_path),
    }

    channel.basic_publish(
        exchange="",
        routing_key="yard.plates",
        body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        properties=pika.BasicProperties(delivery_mode=2),
    )
    print(f"{image_path.name}: {payload['plates_detected'] or 'номер не найден'}")

connection.close()
print("Готово.")