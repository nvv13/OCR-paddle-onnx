#!/usr/bin/env python3
"""
OCR-пайплайн на основе https://github.com/Natalia-Alexandrova/OCR-paddle-onnx
Адаптирован для CPU (i5-4440, 16 GB RAM).
Поддерживает распознавание русского и английского текста.
Для таблиц использует простую эвристику: сортировка блоков по строкам/столбцам.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# Импорт постпроцессинга DB из репозитория
try:
    from postprocess_db import DBPostProcess
except ImportError:
    print("Ошибка: не найден postprocess_db.py. Положите его рядом со скриптом.")
    sys.exit(1)


# ---------------------------------------------------------------------------
# 1. Создание ONNX-сессий
# ---------------------------------------------------------------------------
def create_onnx_sessions(det_model_path: str, rec_model_path: str):
    """Создаёт сессии ONNX Runtime с оптимизацией под CPU."""
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Для i5-4440 (4 ядра) имеет смысл ограничить intra-op потоки.
    sess_options.intra_op_num_threads = 4
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    providers = ["CPUExecutionProvider"]
    det_session = ort.InferenceSession(
        det_model_path, providers=providers, sess_options=sess_options
    )
    rec_session = ort.InferenceSession(
        rec_model_path, providers=providers, sess_options=sess_options
    )

    print(f"Det model input:  {det_session.get_inputs()[0].shape}")
    print(f"Rec model input:  {rec_session.get_inputs()[0].shape}")
    print(f"Rec model output: {rec_session.get_outputs()[0].shape}")

    return det_session, rec_session


# ---------------------------------------------------------------------------
# 2. Загрузка словаря символов
# ---------------------------------------------------------------------------
def load_charset(dict_path: str, n_classes: int):
    """Загружает charset из dict.txt, добавляя blank-символ в начало."""
    charset = [""]  # blank для CTC
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            charset.append(line.rstrip("\n"))
    # Дополняем, если классов больше, чем символов в словаре
    if len(charset) < n_classes:
        charset += [" "] * (n_classes - len(charset))
    return charset


# ---------------------------------------------------------------------------
# 3. Препроцессинг для детекции
# ---------------------------------------------------------------------------
import math  # добавьте, если ещё не импортирован

def resize_image_det(img: np.ndarray, target_size: int = None):
    """Уменьшает изображение и дополняет до размеров, кратных 32."""
    h, w = img.shape[:2]

    # Шаг 1: вычисляем коэффициент масштабирования
    if target_size is not None and max(h, w) > target_size:
        ratio = target_size / max(h, w)
    else:
        ratio = 1.0

    new_h = int(round(h * ratio))
    new_w = int(round(w * ratio))

    # Шаг 2: РЕАЛЬНО изменяем размер (в старой версии этого не было!)
    if (new_h, new_w) != (h, w):
        img_scaled = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        img_scaled = img

    # Шаг 3: дополняем до кратности 32
    target_h = int(math.ceil(new_h / 32.0)) * 32
    target_w = int(math.ceil(new_w / 32.0)) * 32

    pad_h = target_h - new_h
    pad_w = target_w - new_w
    pad_up = pad_h // 2
    pad_down = pad_h - pad_up
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    img_padded = cv2.copyMakeBorder(
        img_scaled, pad_up, pad_down, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )

    # Отладка: должно быть что-то вроде
    # "1304x1312 -> ratio=0.7317 -> 954x960 -> padded 960x960"
    print(f"DEBUG resize: {w}x{h} -> ratio={ratio:.4f} -> "
          f"{new_w}x{new_h} -> padded {img_padded.shape[1]}x{img_padded.shape[0]}")

    # scale = ratio — используется в unletter_box для обратного пересчёта
    return img_padded, ratio, (pad_up, pad_left)




def normalize_image_det(img: np.ndarray):
    """Нормализация RGB-каналов (mean/std из оригинального пайплайна)."""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.0
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255.0
    img = img.astype(np.float32)
    img -= mean
    img /= std
    return img


def preprocess_image_det(image: np.ndarray, target_size: int = None):
    img_resized, scale, padding = resize_image_det(image, target_size)
    img_norm = normalize_image_det(img_resized)
    img_input = np.transpose(img_norm, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
    return img_input, padding, scale


# ---------------------------------------------------------------------------
# 4. Детекция
# ---------------------------------------------------------------------------
def run_detection(session, image: np.ndarray, target_size: int = None):
    input_blob, padding, scale = preprocess_image_det(image, target_size)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_blob})
    prob_map = outputs[0][0, 0].astype(np.float32)

    db = DBPostProcess(thresh=0.5, box_thresh=0.6, unclip_ratio=1.5, max_candidates=1000)
    boxes, scores = db(prob_map)

    # Возвращаем также scale и padding для обратного преобразования
    return boxes, scores, scale, padding


# ---------------------------------------------------------------------------
# 5. Препроцессинг и распознавание текста в боксах
# ---------------------------------------------------------------------------
def order_points(points):
    points = np.array(points).reshape(4, 2)
    sorted_y = points[np.argsort(points[:, 1])]
    top = sorted_y[:2]
    top = top[np.argsort(top[:, 0])]
    bottom = sorted_y[2:]
    bottom = bottom[np.argsort(bottom[:, 0])]
    return np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)


def unletter_box(box, scale, padding):
    pad_ud, pad_lr = padding
    box_np = np.array(box, dtype=np.float32).reshape(4, 2)
    box_np[:, 0] -= pad_lr
    box_np[:, 1] -= pad_ud
    return box_np / scale


def crop_by_wrap(image, box_img, padding_px=8):
    h, w = image.shape[:2]
    quad = box_img.copy()
    quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
    quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
    quad = order_points(quad)

    tl, tr, br, bl = quad
    wA = np.linalg.norm(br - bl)
    wB = np.linalg.norm(tr - tl)
    hA = np.linalg.norm(tr - br)
    hB = np.linalg.norm(tl - bl)

    out_w = int(max(wA, wB)) + 2 * padding_px
    out_h = int(max(hA, hB)) + 2 * padding_px
    if out_w <= 2 or out_h <= 2:
        return None

    dst = np.array(
        [[padding_px, padding_px],
         [out_w - padding_px, padding_px],
         [out_w - padding_px, out_h - padding_px],
         [padding_px, out_h - padding_px]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(image, M, (out_w, out_h))


def preprocess_box_rec(img: np.ndarray, rec_h: int = 48):
    """Приводит вырезанный бокс к входу rec-модели."""
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return None
    new_w = int(w * (rec_h / h))
    new_w = max(new_w, 1)

    img_resized = cv2.resize(img, (new_w, rec_h))
    # Паддинг до степени двойки (как в оригинале)
    rec_w = int(max(new_w, 2 ** int(np.log2(new_w))))
    padded = np.zeros((rec_h, rec_w, 3), dtype=np.uint8)
    padded[:, :new_w, :] = img_resized

    x = padded.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)
    return x


def ctc_greedy_decode(probs, charset, blank_id=0):
    if probs.ndim == 3:
        probs = probs[0]
    ids = np.argmax(probs, axis=1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and i != blank_id and 0 <= i < len(charset):
            out.append(charset[i])
        prev = i
    return "".join(out)


def run_recognition(session, image, boxes, scale, padding, charset, rec_h=48):
    if len(boxes) == 0:
        return []

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    texts = []

    for box in boxes:
        box = np.array(box).reshape(4, 2)
        box_img = unletter_box(box, scale, padding)
        crop = crop_by_wrap(image, box_img, padding_px=8)
        if crop is None:
            texts.append("")
            continue
        rec_input = preprocess_box_rec(crop, rec_h)
        if rec_input is None:
            texts.append("")
            continue
        rec_out = session.run([output_name], {input_name: rec_input})[0]
        texts.append(ctc_greedy_decode(rec_out, charset))

    return texts


# ---------------------------------------------------------------------------
# 6. Полный OCR-пайплайн
# ---------------------------------------------------------------------------
def run_ocr_on_image(det_session, rec_session, charset, image: np.ndarray,
                     det_size: int = 960, rec_h: int = 48):
    """Возвращает список (текст, координаты бокса)."""
    boxes, scores, scale, padding = run_detection(det_session, image, det_size)

    # Обратное преобразование боксов в координаты исходного изображения
    boxes_orig = []
    for box in boxes:
        box_np = unletter_box(np.array(box).reshape(4, 2), scale, padding)
        boxes_orig.append(box_np)

    texts = run_recognition(rec_session, image, boxes, scale, padding, charset, rec_h)
    return list(zip(texts, boxes_orig))


# ---------------------------------------------------------------------------
# 7. Простая логика для таблиц (сортировка блоков)
# ---------------------------------------------------------------------------
def format_as_table(results, y_thresh: float = 10.0):
    """
    Группирует текстовые блоки в строки по y-координате и сортирует по x.
    Возвращает список строк, каждая строка — список текстов.
    """
    if not results:
        return []

    # Центр каждого бокса
    items = []
    for text, box in results:
        ys = box[:, 1]
        xs = box[:, 0]
        cy = float(np.mean(ys))
        cx = float(np.mean(xs))
        items.append((cy, cx, text))

    items.sort(key=lambda t: (t[0], t[1]))

    rows = []
    current_row = []
    current_y = None

    for cy, cx, text in items:
        if current_y is None:
            current_y = cy
            current_row = [(cx, text)]
        elif abs(cy - current_y) <= y_thresh:
            current_row.append((cx, text))
        else:
            current_row.sort(key=lambda t: t[0])
            rows.append([t[1] for t in current_row])
            current_y = cy
            current_row = [(cx, text)]

    if current_row:
        current_row.sort(key=lambda t: t[0])
        rows.append([t[1] for t in current_row])

    return rows


# ---------------------------------------------------------------------------
# 8. CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="OCR-пайплайн (PaddleOCR ONNX) для CPU"
    )
    parser.add_argument("image", help="Путь к изображению")
    parser.add_argument("--det-model", required=True,
                        help="Путь к det.onnx (PP-OCRv5_det)")
    parser.add_argument("--rec-model", required=True,
                        help="Путь к rec.onnx (eslav-PP-OCRv5_rec)")
    parser.add_argument("--dict", required=True,
                        help="Путь к dict.txt (словарь символов)")
    parser.add_argument("--det-size", type=int, default=960,
                        help="Размер входа det-модели (по умолчанию 960)")
    parser.add_argument("--rec-h", type=int, default=48,
                        help="Высота входа rec-модели (по умолчанию 48)")
    parser.add_argument("--table", action="store_true",
                        help="Вывести результат в виде простой таблицы")
    parser.add_argument("--y-thresh", type=float, default=10.0,
                        help="Порог группировки строк для таблицы (по умолчанию 10 px)")
    args = parser.parse_args()

    if not os.path.isfile(args.image):
        print(f"Изображение не найдено: {args.image}")
        sys.exit(1)

    image = cv2.imread(args.image)
    if image is None:
        print(f"Не удалось прочитать изображение: {args.image}")
        sys.exit(1)

    t0 = time.time()
    det_session, rec_session = create_onnx_sessions(args.det_model, args.rec_model)
    n_classes = rec_session.get_outputs()[0].shape[-1]
    charset = load_charset(args.dict, n_classes)
    print(f"Charset загружен: {len(charset)} символов")
    t_load = time.time() - t0

    t1 = time.time()
    results = run_ocr_on_image(
        det_session, rec_session, charset, image,
        det_size=args.det_size, rec_h=args.rec_h
    )
    t_infer = time.time() - t1

    print(f"\n⏱  Загрузка моделей: {t_load:.2f} с")
    print(f"⏱  Инференс:        {t_infer:.2f} с")
    print(f"📄 Найдено блоков:  {len(results)}\n")

    if args.table:
        rows = format_as_table(results, y_thresh=args.y_thresh)
        print("=== Таблица ===")
        for i, row in enumerate(rows, 1):
            print(f"Строка {i:2d}: " + " | ".join(row))
    else:
        print("=== Распознанный текст (сверху вниз, слева направо) ===")
        # Сортируем для читаемости
        sorted_results = sorted(
            results,
            key=lambda t: (
                float(np.mean(t[1][:, 1])),  # y
                float(np.mean(t[1][:, 0])),  # x
            ),
        )
        for text, _ in sorted_results:
            if text.strip():
                print(text)


if __name__ == "__main__":
    main()