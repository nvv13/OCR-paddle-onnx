
дело происходит на Windows 11
 устанавливаем:
~~~
VC_redist.x64.exe
python-3.14.2-amd64.exe в C:\Python3

C:\Python3\Scripts\pip.exe install -r requirements.txt
C:\Python3\Scripts\pip.exe install flask
C:\Python3\python.exe -m pip install --upgrade pip
~~~


проверка ocr_pipeline.py
~~~

C:\Python3\python ocr_pipeline.py ^
   screenshot_ru.PNG               ^
 --det-model onnx_models\det\det.onnx ^
 --rec-model onnx_models\rec\eslav_PP-OCRv5_rec_infer.onnx ^
 --dict onnx_models\rec\eslav_dict.txt
~~~



далее запускаем 
~~~

app2.py
~~~

... и открываем в браузере
[http://127.0.0.1:5000/](http://127.0.0.1:5000/)



