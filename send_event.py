from datetime import datetime
import json
from pathlib import Path
import re
import time
import pika
from rapidocr_onnxruntime import RapidOCR

# --- НАСТРОЙКИ ---
PLATES_DIR = Path(r"C:\plates")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
CAMERA_ID = "test_cam_1"

RABBIT_HOST = "localhost"
RABBIT_PORT = 5672
RABBIT_VHOST = "/"
RABBIT_USER = "guest"
RABBIT_PASS = "guest"
RABBIT_QUEUE = "yard.plates"

# Защита от дублей: сколько секунд не отправлять повторно тот же номер с той же камеры
DEDUP_TTL_SECONDS = 45

# --- НОРМАЛИЗАЦИЯ РОССИЙСКИХ НОМЕРОВ ---
RU_LETTERS = "АВЕКМНОРСТУХ"
LAT_TO_RU = str.maketrans({
    "A": "А", "B": "В", "E": "Е", "K": "К", "M": "М",
    "H": "Н", "O": "О", "P": "Р", "C": "С", "T": "Т",
    "Y": "У", "X": "Х",
})
DIG_TO_LET = {"0": "О", "8": "В", "4": "А"}
LET_TO_DIG = {"О": "0", "В": "8", "З": "3", "Б": "6", "Ч": "4"}

# --- ПОДДЕРЖКА КИТАЙСКИХ НОМЕРОВ (ПОСЛЕ ПРОВЕРКИ РФ) ---
CN_PROVINCES = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵青藏川宁琼港澳"
CN_PLATE_RE = re.compile(rf"[{CN_PROVINCES}][A-Z][A-Z0-9]{{5}}")


def fix_ru_window(s: str) -> str | None:
    tpl = "LDDDLL" + "D" * (len(s) - 6)
    out = []
    for ch, t in zip(s, tpl):
        if t == "L":
            ch = DIG_TO_LET.get(ch, ch)
            if ch not in RU_LETTERS:
                return None
        else:
            ch = LET_TO_DIG.get(ch, ch)
            if not ch.isdigit():
                return None
        out.append(ch)
    return "".join(out)


def find_ru_plate(text: str) -> str | None:
    s = re.sub(r"[^A-Z0-9А-Я]", "", text.upper().translate(LAT_TO_RU))
    for i in range(len(s)):
        for n in (9, 8):
            if i + n <= len(s):
                fixed = fix_ru_window(s[i:i + n])
                if fixed:
                    return fixed
    return None


def find_cn_plate(text: str) -> str | None:
    cleaned = re.sub(r"[\s·•.\-_/]+", "", text.upper())
    match = CN_PLATE_RE.search(cleaned)
    return match.group(0) if match else None


def extract_plates(result) -> list[dict]:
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
    for a in items:
        for b in items:
            if a is b or a["x"] >= b["x"]:
                continue
            if abs(a["cy"] - b["cy"]) < max(a["h"], b["h"]):
                candidates.append((
                    a["text"] + b["text"],
                    min(a["score"], b["score"]),
                    f"{a['text']} + {b['text']}",
                ))

    plates = []
    seen = set()

    for text, score, raw in candidates:
        p = find_ru_plate(text)
        if p and p not in seen:
            seen.add(p)
            plates.append({
                "plate": p,
                "country": "RU",
                "raw": raw,
                "score": round(score, 2),
            })

    for text, score, raw in candidates:
        cn = find_cn_plate(text)
        if cn and cn not in seen:
            seen.add(cn)
            plates.append({
                "plate": cn,
                "country": "CN",
                "raw": raw,
                "score": round(score, 2),
            })

    return plates


def is_duplicate(cache: dict[tuple[str, str], float], camera_id: str, plate: str, now_ts: float, ttl: int) -> bool:
    key = (camera_id, plate)
    last_ts = cache.get(key)
    if last_ts is not None and (now_ts - last_ts) < ttl:
        return True
    cache[key] = now_ts
    return False


def main() -> None:
    if not PLATES_DIR.exists():
        print("Папка не найдена:", PLATES_DIR)
        raise SystemExit(1)

    images = sorted(
        p for p in PLATES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )
    if not images:
        print("В папке нет изображений:", PLATES_DIR)
        raise SystemExit(1)

    print(f"Найдено изображений: {len(images)}")
    engine = RapidOCR()
    seen_cache: dict[tuple[str, str], float] = {}

    params = pika.ConnectionParameters(
        host=RABBIT_HOST,
        port=RABBIT_PORT,
        virtual_host=RABBIT_VHOST,
        credentials=pika.PlainCredentials(RABBIT_USER, RABBIT_PASS),
    )
    connection = pika.BlockingConnection(params)
    channel = connection.channel()
    channel.queue_declare(queue=RABBIT_QUEUE, durable=True)

    sent_count = 0
    skipped_dups = 0

    for image_path in images:
        try:
            image_bytes = image_path.read_bytes()
            result, _ = engine(image_bytes)
        except Exception as exc:
            print(f"[ОШИБКА] {image_path.name}: {exc}")
            continue

        plates = extract_plates(result) if result else []
        now_ts = time.monotonic()

        unique_plates = []
        for p_item in plates:
            if not is_duplicate(seen_cache, CAMERA_ID, p_item["plate"], now_ts, DEDUP_TTL_SECONDS):
                unique_plates.append(p_item)
            else:
                skipped_dups += 1

        if plates and not unique_plates:
            print(f"{image_path.name}: дубль в пределах {DEDUP_TTL_SECONDS} сек — пропущено")
            continue

        payload = {
            "timestamp": datetime.now().isoformat(),
            "camera_id": CAMERA_ID,
            "plates_detected": [p["plate"] for p in unique_plates],
            "plates_details": unique_plates,
            "image": str(image_path),
        }

        channel.basic_publish(
            exchange="",
            routing_key=RABBIT_QUEUE,
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            properties=pika.BasicProperties(delivery_mode=2),
        )
        sent_count += 1
        print(f"{image_path.name}: {payload['plates_detected'] or 'номер не найден'}")

    connection.close()
    print(f"Готово. Отправлено событий: {sent_count}, отсеяно дублей: {skipped_dups}.")


if __name__ == "__main__":
    main()