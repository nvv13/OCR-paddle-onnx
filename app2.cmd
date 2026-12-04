mode con cp select=1251

@echo off

REM C:\Python3\python ocr_pipeline.py ^
REM    screenshot_ru.PNG               ^
REM  --det-model onnx_models\det\det.onnx ^
REM  --rec-model onnx_models\rec\eslav_PP-OCRv5_rec_infer.onnx ^
REM  --dict onnx_models\rec\eslav_dict.txt

echo 'Запускаем app2.py'
start C:\Python3\python app2.py
timeout 3
echo 'Открываем http://127.0.0.1:5000/'
start http://127.0.0.1:5000/












