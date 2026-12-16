# DeepSeek-OCR-2

`api.py` y `app.py` utilizan `deepseek-ai/DeepSeek-OCR-2`. `benchmark.py` importa la misma API.

Integracion basada en el ejemplo offline oficial de vLLM: https://recipes.vllm.ai/deepseek-ai/DeepSeek-OCR-2

La receta requiere vLLM >= 0.16.0; el entorno comunicado por el usuario tiene 0.18.0+cu130. Esto no sustituye comprobar la carga en el servidor.

Desde esta carpeta, en el entorno del servidor:

```sh
uvicorn api:app --host 0.0.0.0 --port 8000
```

Se conservan prompt, SamplingParams, NGramPerReqLogitsProcessor, parser (umbral definido en ci_parser.py) y procedimiento de benchmark. `/ocr/` y `/benchmark/` mantienen el formato de respuesta.

Los resultados historicos de `experimento/*/resultado/deepseek` corresponden a la configuracion anterior; este cambio no los recalcula ni los renombra. Para nuevas mediciones usar una carpeta separada, por ejemplo `resultado/deepseek_ocr2`, mediante `--output` del cliente. El evaluador experimental existente continua leyendo `resultado/deepseek` con la etiqueta DeepSeek-OCR; no debe utilizarse para etiquetar mediciones nuevas de OCR 2 sin adaptar esa configuracion.

Cambio validado con analisis de sintaxis y configuracion, sin descargar pesos ni ejecutar inferencias. Es necesario copiar esta version al servidor y reiniciar la API para utilizar el nuevo modelo.

## Consola REST y ajustes para una RTX 3060

El cliente `test_deepseekocr/batch_ocr_to_csv.py` muestra URL, estado HTTP y cuerpo completo de cada respuesta antes de intentar interpretarla. No se agregan archivos de depuracion. `resultados_raw.csv` conserva el texto crudo, como antes. Respuestas sin `raw`/`parsed` se registran como errores en vez de guardar diccionarios vacios silenciosamente. El cuerpo de respuesta puede contener datos personales de los documentos.

La API agrega `model`, `configuration` y diagnosticos por salida: longitud raw, motivo de finalizacion, presencia de tags de grounding y campos vacios. El parser se conserva: texto raw sin tags puede producir campos vacios.

La configuracion compartida por API y script local fija una GPU, una imagen por prompt y una secuencia concurrente; el presupuesto de memoria vLLM es 0.85. Es un ajuste para la carga secuencial y deja margen de memoria, no una garantia de mayor velocidad ni de ausencia de OOM. No se modifican el prompt, la temperatura, el procesador n-gram ni el procedimiento de medicion. No se fuerza eager ni se cambia precision.

Opciones del servidor (leer al iniciar el proceso):

```sh
export DEEPSEEK_GPU_MEMORY_UTILIZATION=0.85
export DEEPSEEK_MAX_NUM_SEQS=1
export DEEPSEEK_MAX_TOKENS=8192
uvicorn api:app --host 0.0.0.0 --port 8000
```

`DEEPSEEK_MAX_TOKENS` permite probar limites menores, por ejemplo 2048, para documentos cortos. Es un limite, no una cantidad fija de tokens generados: reducirlo no garantiza acelerar respuestas que ya terminan antes y puede truncar documentos (ver `finish_reason=length`). El valor predeterminado conserva 8192, igual que la receta offline de vLLM. Los ajustes de memoria y concurrencia son decisiones locales para este protocolo, no valores recomendados especificamente para RTX 3060 por la receta.

Reiniciar la API tras cambiar variables. Antes de repetir lotes, inspeccionar una sola respuesta. La configuracion no corrige una URL que apunta a otro modelo. Validacion realizada con respuestas simuladas y comprobaciones estaticas, sin nuevas inferencias.
