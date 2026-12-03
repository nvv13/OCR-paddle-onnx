#!/usr/bin/env python3
"""Flask-интерфейс для OCR-пайплайна (PaddleOCR ONNX на CPU)."""

import os
import time
import base64

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify

from ocr_pipeline import (
    create_onnx_sessions, load_charset, run_ocr_on_image, format_as_table
)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32 MB

MODELS_DIR = os.environ.get('MODELS_DIR', './onnx_models')
DET_MODEL = os.path.join(MODELS_DIR, 'det/det.onnx')
REC_MODEL = os.path.join(MODELS_DIR, 'rec/eslav_PP-OCRv5_rec_infer.onnx')
DICT_PATH = os.path.join(MODELS_DIR, 'rec/eslav_dict.txt')

# --- Загружаем модели ОДИН РАЗ при старте -------------------------------
print("=" * 60)
print("Загрузка ONNX-моделей...")
t0 = time.time()
det_session, rec_session = create_onnx_sessions(DET_MODEL, REC_MODEL)
n_classes = rec_session.get_outputs()[0].shape[-1]
charset = load_charset(DICT_PATH, n_classes)
print(f"Модели загружены за {time.time() - t0:.2f} с, "
      f"charset: {len(charset)} символов")
print("=" * 60)

ALLOWED = {'png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff', 'webp'}


def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED


def boxes_to_list(boxes):
    """numpy → JSON-сериализуемый список."""
    return [b.tolist() if hasattr(b, 'tolist') else list(b) for b in boxes]


@app.route('/')
def index():
    return render_template('index2.html')


@app.route('/api/ocr', methods=['POST'])
def api_ocr():
    if 'image' not in request.files:
        return jsonify({'error': 'Файл не загружен'}), 400

    file = request.files['image']
    if not file.filename:
        return jsonify({'error': 'Пустое имя файла'}), 400
    if not allowed_file(file.filename):
        return jsonify(
            {'error': f'Неподдерживаемый формат. Разрешены: {", ".join(sorted(ALLOWED))}'}
        ), 400

    # Параметры
    table_mode = request.form.get('table_mode', 'false').lower() == 'true'
    try:
        det_size = int(request.form.get('det_size', 960))
        y_thresh = float(request.form.get('y_thresh', 10.0))
    except ValueError:
        return jsonify({'error': 'Некорректные параметры'}), 400

    # Читаем изображение
    arr = np.frombuffer(file.read(), np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({'error': 'Не удалось прочитать изображение'}), 400

    h, w = image.shape[:2]

    # Инференс
    t1 = time.time()
    try:
        results = run_ocr_on_image(
            det_session, rec_session, charset, image,
            det_size=det_size, rec_h=48,
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Ошибка OCR: {e}'}), 500
    infer_time = time.time() - t1

    # Сортировка по y, затем по x
    sorted_results = sorted(
        results,
        key=lambda t: (float(np.mean(t[1][:, 1])), float(np.mean(t[1][:, 0]))),
    )

    full_text = "\n".join(t for t, _ in sorted_results if t.strip())

    rows = format_as_table(results, y_thresh=y_thresh) if table_mode else []

    # Превью (уменьшаем, чтобы не гонять мегабайты)
    max_side = 1400
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        small = cv2.resize(image, (int(w * scale), int(h * scale)))
    else:
        small = image
    _, buf = cv2.imencode('.png', small, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    preview_b64 = base64.b64encode(buf.tobytes()).decode('utf-8')

    return jsonify({
        'ok': True,
        'infer_time': round(infer_time, 3),
        'image_size': [w, h],
        'num_blocks': len(results),
        'full_text': full_text,
        'rows': rows,
        'blocks': [
            {'text': t, 'box': boxes_to_list(b)}
            for t, b in sorted_results
        ],
        'preview': f'data:image/png;base64,{preview_b64}',
    })


@app.route('/api/health')
def health():
    return jsonify({
        'status': 'ok',
        'charset_size': len(charset),
        'models': {
            'det':  os.path.exists(DET_MODEL),
            'rec':  os.path.exists(REC_MODEL),
            'dict': os.path.exists(DICT_PATH),
        },
    })


if __name__ == '__main__':
    # threaded=True — несколько запросов одновременно.
    # ONNX Runtime безопасен для параллельного inference.
    print("start")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)