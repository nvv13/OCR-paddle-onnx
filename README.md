
[README_ORIGINAL](README.orig)


This is a quick and dirty adaptation of code, done with the help of AI.

## Thanks to Natalia-Alexandrova for his [project](https://github.com/Natalia-Alexandrova/OCR-paddle-onnx).




дело происходит на Windows 11
 устанавливаем:
~~~
может понадобится для onnxruntime.dll, поставить VC_redist
[VC_redist.x64.exe](https://aka.ms/vc14/vc_redist.x64.exe)
или
[vc_redist.x86.exe](https://aka.ms/vc14/vc_redist.x86.exe)


ставим
[python-3.14.2-amd64.exe](https://www.python.org/ftp/python/3.14.2/python-3.14.2-amd64.exe)
или
[python-3.14.2.exe](https://www.python.org/ftp/python/3.14.2/python-3.14.2.exe)
  в C:\Python3


C:\Python3\Scripts\pip.exe install -r requirements.txt
C:\Python3\Scripts\pip.exe install flask
~~~


на Linux
~~~
pip install -r requirements.txt
pip install flask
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



