import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

import cv2
import pika
from rapidocr_onnxruntime import RapidOCR

# --- Настройки видеопотока, подтверждения и дедупликации ---
CAMERA_ID = "video_cam_1"           # Идентификатор камеры для отправки в 1С
DEDUP_TTL_SECONDS = 30              # Запрет повторной отправки одного номера в течение N секунд
PROCESS_EVERY_N_FRAMES = 12         # Пропускаем кадры: отправляем в OCR каждый 12-й кадр

CONFIRM_HITS = 2                    # Сколько раз номер должен попасться, чтобы подтвердиться
CONFIRM_WINDOW_SECONDS = 8.0        # Окно времени (в секундах) для набора CONFIRM_HITS
MIN_SCORE = 0.65                    # Минимальный порог уверенности OCR (от 0.0 до 1.0)
EVENTS_FILE = Path(r"C:\plates\events.jsonl")

# --- Настройки подключения к RabbitMQ ---
RABBIT_HOST = "localhost"
RABBIT_PORT = 5672
RABBIT_VHOST = "/"
RABBIT_USER = "guest"
RABBIT_PASS = "guest"
RABBIT_EXCHANGE = "yard.events"
RABBIT_QUEUE = "yard.plates"
RABBIT_BINDING_KEY = "plates.#"
RABBIT_ROUTING_KEY = f"plates.video.{CAMERA_ID}"

# --- Правила российских номеров и автоисправление опечаток OCR ---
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
    """Проверяет, есть ли код региона в списке допустимых регионов РФ."""
    return region in REGIONS_2 or region in REGIONS_3


def fix_ru_window(s: str) -> str | None:
    """Проверяет окно из 8 или 9 символов по маске РФ-номера и подменяет перепутанные буквы/цифры."""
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
    """Ищет в строке распознанного текста валидный российский номер (сначала 9-значный, затем 8-значный)."""
    s = re.sub(r"[^A-Z0-9А-Я]", "", text.upper().translate(LAT_TO_RU))
    for n in (9, 8):
        for i in range(len(s) - n + 1):
            fixed = fix_ru_window(s[i:i + n])
            if fixed and valid_region(fixed[6:]):
                return fixed
    return None


def extract_plates(result, min_score: float = MIN_SCORE) -> list[dict]:
    """Отбирает блоки OCR с достаточным score, склеивает соседние на одной строке и извлекает номера."""
    items = []
    for box, text, score in result:
        sc = float(score)
        if sc < min_score:
            continue
        ys = [p[1] for p in box]
        items.append({
            "x": box[0][0],
            "cy": sum(ys) / 4,
            "h": max(ys) - min(ys),
            "text": text,
            "score": sc,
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


def enhance_frame(img):
    """Увеличивает кадр (если меньше 1200 px) и усиливает контраст яркости через CLAHE."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest < 1200:
        scale = 1200 / longest
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def recognize_frame(engine, frame, min_score: float = MIN_SCORE, use_enhance: bool = False) -> tuple[list[dict], list[str]]:
    """
    Считывает текст с текущего кадра (numpy-массив `frame`) через RapidOCR;
    при флаге `--enhance` и пустом результате повторяет на улучшенном кадре.
    """
    result, _ = engine(frame)
    raw_texts = [str(x[1]) for x in (result or [])]
    plates = extract_plates(result, min_score=min_score) if result else []
    if plates:
        return plates, raw_texts

    if use_enhance:
        enh_res, _ = engine(enhance_frame(frame))
        enh_texts = [str(x[1]) for x in (enh_res or [])]
        plates = extract_plates(enh_res, min_score=min_score) if enh_res else []
        return plates, raw_texts + enh_texts

    return plates, raw_texts


def is_truncated_of_recent(
    plate: str,
    sent_cache: dict[tuple[str, str], float],
    now_ts: float,
    ttl: float,
) -> bool:
    """Отсекает укороченный вариант номера, если более длинный номер с тем же началом уже уходил."""
    if len(plate) < 8:
        return False
    prefix6 = plate[:6]
    for (cam, prev_plate), ts in sent_cache.items():
        if cam != CAMERA_ID or (now_ts - ts) > ttl:
            continue
        if prev_plate.startswith(prefix6) and len(prev_plate) > len(plate):
            return True
    return False


def record_and_confirm(
    hits_cache: dict[tuple[str, str], list[float]],
    camera_id: str,
    plate: str,
    now_ts: float,
    required_hits: int,
    window_sec: float,
) -> tuple[bool, int]:
    """Сохраняет попадание номера в скользящее окно и проверяет, набрано ли нужное число хитов."""
    key = (camera_id, plate)
    timestamps = [t for t in hits_cache.get(key, []) if (now_ts - t) <= window_sec]
    timestamps.append(now_ts)
    hits_cache[key] = timestamps
    count = len(timestamps)
    return count >= required_hits, count


def append_event_log(payload: dict) -> None:
    EVENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(EVENTS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


class Publisher:
    """Отправляет подтверждённые события в RabbitMQ через exchange yard.events."""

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
            blocked_connection_timeout=15,
            socket_timeout=5,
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


def main() -> None:
    """Открывает видеоисточник, по очереди считывает кадры и отправляет подтверждённые номера."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=r"C:\plates\test.mp4")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--enhance", action="store_true")
    parser.add_argument("--min-score", type=float, default=MIN_SCORE)
    parser.add_argument("--hits", type=int, default=CONFIRM_HITS)
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Не удалось открыть видеоисточник:", source)
        raise SystemExit(1)

    engine = RapidOCR()
    publisher = Publisher()
    hits_cache: dict[tuple[str, str], list[float]] = {}
    sent_cache: dict[tuple[str, str], float] = {}
    frame_idx = 0
    sent = 0

    print(
        f"Старт обработки видео: {source} "
        f"(min_score={args.min_score}, hits={args.hits}/{CONFIRM_WINDOW_SECONDS}s, ttl={DEDUP_TTL_SECONDS}s)"
    )
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print(f"Видео завершено. Всего кадров: {frame_idx}, отправлено в очередь: {sent}.")
                break

            frame_idx += 1
            if frame_idx % PROCESS_EVERY_N_FRAMES == 0:
                plates, raw_texts = recognize_frame(
                    engine,
                    frame,
                    min_score=args.min_score,
                    use_enhance=args.enhance,
                )
                if args.debug:
                    print(f"[Кадр {frame_idx}] OCR={raw_texts} -> plates={[p['plate'] for p in plates]}")

                if plates:
                    best = plates[0]
                    best_plate = best["plate"]
                    now_ts = time.monotonic()

                    if is_truncated_of_recent(best_plate, sent_cache, now_ts, DEDUP_TTL_SECONDS):
                        if args.debug:
                            print(f"[Кадр {frame_idx}] {best_plate}: пропущен как укороченный вариант недавнего номера")
                        continue

                    last_sent = sent_cache.get((CAMERA_ID, best_plate))
                    if last_sent is not None and (now_ts - last_sent) < DEDUP_TTL_SECONDS:
                        if args.debug:
                            print(f"[Кадр {frame_idx}] {best_plate}: дубль в пределах {DEDUP_TTL_SECONDS}с")
                        continue

                    confirmed, hit_count = record_and_confirm(
                        hits_cache,
                        CAMERA_ID,
                        best_plate,
                        now_ts,
                        required_hits=args.hits,
                        window_sec=CONFIRM_WINDOW_SECONDS,
                    )
                    if not confirmed:
                        if args.debug:
                            print(f"[Кадр {frame_idx}] {best_plate}: подтверждение {hit_count}/{args.hits}")
                        continue

                    payload = {
                        "timestamp": datetime.now().isoformat(),
                        "camera_id": CAMERA_ID,
                        "image": f"{source}#frame_{frame_idx}",
                        "best_plate": best_plate,
                        "best_country": best["country"],
                        "best_score": best["score"],
                        "plates_detected": [p["plate"] for p in plates],
                        "plates_details": plates,
                    }

                    append_event_log(payload)
                    if publisher.publish(payload, routing_key=f"plates.video.{CAMERA_ID}"):
                        sent_cache[(CAMERA_ID, best_plate)] = now_ts
                        hits_cache.pop((CAMERA_ID, best_plate), None)
                        sent += 1
                        print(f"[Кадр {frame_idx}] Отправлено в 1С: {best_plate} (score={best['score']})")

            if args.show:
                cv2.imshow("SmartYard Video", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("Остановлено пользователем.")
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()
        publisher.close()


if __name__ == "__main__":
    main()