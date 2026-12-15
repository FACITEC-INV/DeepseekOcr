# DeepSeek-OCR-2

`api.py` y `app.py` utilizan `deepseek-ai/DeepSeek-OCR-2`. `benchmark.py` importa la misma API.

Integracion basada en el ejemplo offline oficial de vLLM: https://recipes.vllm.ai/deepseek-ai/DeepSeek-OCR-2

La receta requiere vLLM >= 0.16.0; el entorno comunicado por el usuario tiene 0.18.0+cu130. Esto no sustituye comprobar la carga en el servidor.

Desde esta carpeta, en el entorno del servidor:

```sh
uvicorn api:app --host 0.0.0.0 --port 8000
```

Se conservan prompt, SamplingParams, NGramPerReqLogitsProcessor, parser (umbral 80) y procedimiento de benchmark. `/ocr/` y `/benchmark/` mantienen el formato de respuesta.

Los resultados historicos de `experimento/*/resultado/deepseek` corresponden a la configuracion anterior; este cambio no los recalcula ni los renombra. Para nuevas mediciones usar una carpeta separada, por ejemplo `resultado/deepseek_ocr2`, mediante `--output` del cliente. El evaluador experimental existente continua leyendo `resultado/deepseek` con la etiqueta DeepSeek-OCR; no debe utilizarse para etiquetar mediciones nuevas de OCR 2 sin adaptar esa configuracion.

Cambio validado con analisis de sintaxis y configuracion, sin descargar pesos ni ejecutar inferencias. Es necesario copiar esta version al servidor y reiniciar la API para utilizar el nuevo modelo.
