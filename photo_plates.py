import argparse
import json
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pika
from rapidocr_onnxruntime import RapidOCR

PLATES_DIR = Path(r"C:\plates")
DONE_DIR = PLATES_DIR / "done"
ERROR_DIR = PLATES_DIR / "errors"
EXPECTED_FILE = PLATES_DIR / "expected.csv"
EVENTS_FILE = PLATES_DIR / "events.jsonl"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
CAMERA_ID = "test_cam_1"
POLL_SECONDS = 2
DEDUP_TTL_SECONDS = 45

RABBIT_HOST = "localhost"
RABBIT_PORT = 5672
RABBIT_VHOST = "/"
RABBIT_USER = "guest"
RABBIT_PASS = "guest"
RABBIT_EXCHANGE = "yard.events"
RABBIT_QUEUE = "yard.plates"
RABBIT_BINDING_KEY = "plates.#"
RABBIT_ROUTING_KEY = f"plates.photo.{CAMERA_ID}"

RU_LETTERS = "АВЕКМНОРСТУХ"
LAT_TO_RU = str.maketrans({
    "A": "А", "B": "В", "E": "Е", "K": "К", "M": "М",
    "H": "Н", "O": "О", "P": "Р", "C": "С", "T": "Т",
    "Y": "У", "X": "Х",
})
DIG_TO_LET = {"0": "О", "8": "В", "4": "А"}
LET_TO_DIG = {"О": "0", "В": "8", "З": "3", "Б": "6", "Ч": "4"}

REGIONS_2 = {f"{i:02d}" for i in range(1, 100) if i != 20}
REGIONS_3 = {
    "102", "113", "116", "121", "122", "123", "124", "125", "126", "134",
    "136", "138", "142", "147", "150", "152", "154", "155", "159", "161",
    "163", "164", "173", "174", "177", "178", "186", "190", "193", "196",
    "197", "198", "199", "550", "702", "716", "750", "761", "763", "774",
    "777", "797", "799", "977",
}


def valid_region(region: str) -> bool:
    return region in REGIONS_2 or region in REGIONS_3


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
    for n in (9, 8):
        for i in range(len(s) - n + 1):
            fixed = fix_ru_window(s[i:i + n])
            if fixed and valid_region(fixed[6:]):
                return fixed
    return None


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

    items.sort(key=lambda it: it["x"])
    candidates = [(it["text"], it["score"], it["text"]) for it in items]
    for i in range(len(items)):
        a = items[i]
        merged_text = a["text"]
        merged_score = a["score"]
        merged_raw = a["text"]
        for j in range(i + 1, len(items)):
            b = items[j]
            if abs(a["cy"] - b["cy"]) < max(a["h"], b["h"]) * 1.2:
                merged_text += b["text"]
                merged_score = min(merged_score, b["score"])
                merged_raw += f" + {b['text']}"
                candidates.append((merged_text, merged_score, merged_raw))

    found: dict[str, dict] = {}
    for text, score, raw in candidates:
        plate = find_ru_plate(text)
        if not plate:
            continue
        current = found.get(plate)
        if current is None or score > current["score"]:
            found[plate] = {
                "plate": plate,
                "country": "RU",
                "raw": raw,
                "score": round(score, 2),
            }

    return sorted(
        found.values(),
        key=lambda p: (len(p["plate"]), p["score"]),
        reverse=True,
    )


def enhance_image(img):
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest < 1200:
        scale = 1200 / longest
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    return cv2.cvtColor(cv2.merge((l_channel, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


def recognize(engine, image_bytes: bytes) -> list[dict]:
    # 1. Считываем текст напрямую из байтов фото через RapidOCR
    result, _ = engine(image_bytes)
    plates = extract_plates(result) if result else []
    if plates:
        return plates

    # 2. Если номер не нашёлся — декодируем фото в массив OpenCV и пробуем повторно после улучшения
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return []
    result, _ = engine(enhance_image(img))
    return extract_plates(result) if result else []


def normalize_expected(plate: str) -> str:
    s = re.sub(r"[\s·•.\-_/]+", "", plate.upper())
    return s.translate(LAT_TO_RU)


def load_expected() -> dict[str, str]:
    expected: dict[str, str] = {}
    if not EXPECTED_FILE.exists():
        return expected
    raw = EXPECTED_FILE.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1251")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = re.split(r"[;,\t]", line, maxsplit=1)
        if len(parts) != 2:
            continue
        name, plate = parts[0].strip().lower(), parts[1].strip()
        if name and plate:
            expected[name] = normalize_expected(plate)
    return expected


def check_expected(name: str, best_plate: str, expected: dict[str, str], stats: dict) -> None:
    key = name.lower()
    if key not in expected:
        return
    stats["total"] += 1
    got = best_plate or "ничего"
    if got == expected[key]:
        stats["ok"] += 1
    else:
        stats["fails"].append((name, expected[key], got))


def print_stats(stats: dict) -> None:
    if stats["total"] == 0:
        return
    percent = stats["ok"] * 100 / stats["total"]
    print(f"Точность: {stats['ok']} из {stats['total']} ({percent:.0f}%)")
    for name, exp, got in stats["fails"]:
        print(f"  {name}: ожидалось {exp}, получено {got}")


def is_duplicate(cache: dict, camera_id: str, plate: str, now_ts: float, ttl: int) -> bool:
    last_ts = cache.get((camera_id, plate))
    return last_ts is not None and (now_ts - last_ts) < ttl


def unique_path(folder: Path, name: str) -> Path:
    target = folder / name
    if not target.exists():
        return target
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return folder / f"{target.stem}_{stamp}{target.suffix}"


def append_event_log(payload: dict) -> None:
    EVENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(EVENTS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


class Publisher:
    def __init__(self) -> None:
        self.connection = None
        self.channel = None

    def connect(self) -> None:
        params = pika.ConnectionParameters(
            host=RABBIT_HOST,
            port=RABBIT_PORT,
            virtual_host=RABBIT_VHOST,
            credentials=pika.PlainCredentials(RABBIT_USER, RABBIT_PASS),
            heartbeat=60,
            blocked_connection_timeout=30,
        )
        self.connection = pika.BlockingConnection(params)
        self.channel = self.connection.channel()
        self.channel.exchange_declare(
            exchange=RABBIT_EXCHANGE,
            exchange_type="topic",
            durable=True,
        )
        self.channel.queue_declare(queue=RABBIT_QUEUE, durable=True)
        self.channel.queue_bind(
            exchange=RABBIT_EXCHANGE,
            queue=RABBIT_QUEUE,
            routing_key=RABBIT_BINDING_KEY,
        )

    def close(self) -> None:
        try:
            if self.connection is not None and self.connection.is_open:
                self.connection.close()
        except Exception:
            pass
        self.connection = None
        self.channel = None

    def publish(self, payload: dict, routing_key: str = RABBIT_ROUTING_KEY) -> bool:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        for _ in range(2):
            try:
                if (
                    self.connection is None
                    or self.connection.is_closed
                    or self.channel is None
                    or self.channel.is_closed
                ):
                    self.connect()
                self.channel.basic_publish(
                    exchange=RABBIT_EXCHANGE,
                    routing_key=routing_key,
                    body=body,
                    properties=pika.BasicProperties(
                        delivery_mode=2,
                        content_type="application/json",
                    ),
                )
                return True
            except (pika.exceptions.AMQPError, OSError) as exc:
                print(f"[RabbitMQ] {exc}")
                self.close()
        return False

    def idle(self, seconds: float) -> None:
        if self.connection is not None and self.connection.is_open:
            try:
                self.connection.sleep(seconds)
                return
            except (pika.exceptions.AMQPError, OSError):
                self.close()
        time.sleep(seconds)


def process_file(path: Path, engine, publisher: Publisher, cache: dict,
                 expected: dict[str, str], stats: dict) -> bool:
    # Читаем файл фото с диска в байты и запускаем распознавание
    image_bytes = path.read_bytes()
    plates = recognize(engine, image_bytes)
    best = plates[0] if plates else None
    best_plate = best["plate"] if best else ""
    now_ts = time.monotonic()
    dest = unique_path(DONE_DIR, path.name)

    if best and is_duplicate(cache, CAMERA_ID, best_plate, now_ts, DEDUP_TTL_SECONDS):
        check_expected(path.name, best_plate, expected, stats)
        shutil.move(str(path), str(dest))
        print(f"{path.name}: {best_plate} дубль в пределах {DEDUP_TTL_SECONDS} сек, пропущено")
        return True

    payload = {
        "timestamp": datetime.now().isoformat(),
        "camera_id": CAMERA_ID,
        "image": str(dest),
        "best_plate": best_plate,
        "best_country": best["country"] if best else "",
        "best_score": best["score"] if best else 0.0,
        "plates_detected": [p["plate"] for p in plates],
        "plates_details": plates,
    }

    append_event_log(payload)

    if not publisher.publish(payload, routing_key=f"plates.photo.{CAMERA_ID}"):
        print(f"{path.name}: RabbitMQ недоступен, повторю позже")
        return False

    if best:
        cache[(CAMERA_ID, best_plate)] = now_ts
    check_expected(path.name, best_plate, expected, stats)
    shutil.move(str(path), str(dest))
    print(f"{path.name}: {best_plate or 'номер не найден'}")
    return True


def pending_images() -> list[Path]:
    # Ищем в PLATES_DIR только файлы с нужным расширением фото
    return sorted(
        p for p in PLATES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    if not PLATES_DIR.exists():
        print("Папка не найдена:", PLATES_DIR)
        raise SystemExit(1)

    DONE_DIR.mkdir(exist_ok=True)
    ERROR_DIR.mkdir(exist_ok=True)

    engine = RapidOCR()
    expected = load_expected()
    stats = {"total": 0, "ok": 0, "fails": []}
    cache: dict = {}
    sizes: dict[Path, int] = {}
    publisher = Publisher()

    if args.once:
        print("Режим: разовая обработка папки")
    else:
        print("Режим: слежение за папкой, остановка Ctrl+C")
    print("Папка:", PLATES_DIR)
    if expected:
        print("Эталонных номеров в expected.csv:", len(expected))

    try:
        while True:
            # Перебираем найденные фото в папке
            for path in pending_images():
                try:
                    # Проверяем размер файла, чтобы не прочитать фото, которое ещё копируется в папку
                    size = path.stat().st_size
                except OSError:
                    continue
                if not args.once and (size == 0 or sizes.get(path) != size):
                    sizes[path] = size
                    continue
                try:
                    # Считываем и обрабатываем фото
                    finished = process_file(path, engine, publisher, cache, expected, stats)
                except OSError as exc:
                    print(f"[ОШИБКА ДОСТУПА] {path.name}: {exc}")
                    continue
                except Exception as exc:
                    print(f"[ОШИБКА] {path.name}: {exc}")
                    try:
                        shutil.move(str(path), str(unique_path(ERROR_DIR, path.name)))
                    except OSError:
                        pass
                    finished = True
                if finished:
                    sizes.pop(path, None)
            if args.once:
                break
            publisher.idle(POLL_SECONDS)
    except KeyboardInterrupt:
        print("Остановлено.")
    finally:
        publisher.close()
        print_stats(stats)


if __name__ == "__main__":
    main()