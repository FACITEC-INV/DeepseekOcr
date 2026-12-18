from inference_config import MODEL, engine_options, generation_limit

from benchmark_metrics import Benchmark

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from PIL import Image
from io import BytesIO

from vllm import LLM, SamplingParams
from vllm.model_executor.models.deepseek_ocr import NGramPerReqLogitsProcessor

from ci_parser import CIParser

metrics = None

app = FastAPI(title="DeepSeek OCR 2 API")

llm = None
parser = None

# -----------------------------
# 🔹 Startup
# -----------------------------
@app.on_event("startup")
async def startup_event():
    global metrics
    metrics = Benchmark()
    global llm, parser

    llm = LLM(
        model=MODEL,
        **engine_options(),
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        logits_processors=[NGramPerReqLogitsProcessor]
    )

    parser = CIParser()
    metrics.loaded()

    print(f"DeepSeek-OCR-2: arranque completado en {metrics.load_time:.3f} segundos (modelo y parser)", flush=True)

# -----------------------------
# 🔹 Shutdown
# -----------------------------
@app.on_event("shutdown")
async def shutdown_event():
    global llm, parser

    if llm:
        llm.shutdown()
        print("🛑 DeepSeek OCR 2 cerrado")

    if parser:
        parser.close()
        print("🛑 CIParser cerrado")

# -----------------------------
# 🔹 OCR
# -----------------------------
@app.post("/benchmark/")
@app.post("/ocr/")
async def ocr_image(file: UploadFile = File(...)):
    global llm, parser

    if llm is None or parser is None:
        return JSONResponse({"error": "Modelo no inicializado"}, status_code=500)

    try:
        # Leer imagen
        image_bytes = await file.read()
        image = Image.open(BytesIO(image_bytes)).convert("RGB")

        # Prompt OCR
        prompt = "<image>\n<|grounding|>Convert the document to markdown."
        model_input = [{
            "prompt": prompt,
            "multi_modal_data": {"image": image}
        }]

        # Parámetros de generación
        sampling_param = SamplingParams(
            temperature=0.0,
            max_tokens=generation_limit(),
            extra_args=dict(
                ngram_size=30,
                window_size=90,
                whitelist_token_ids={128821, 128822},
            ),
            skip_special_tokens=False,
        )

        # Inferencia
        outputs, benchmark = metrics.measure(lambda: llm.generate(model_input, sampling_param))

        results = []
        for output in outputs:
            ocr_text = output.outputs[0].text
            parsed = parser.parse(ocr_text)

            results.append({
                "raw": ocr_text,
                "parsed": parsed,
                "diagnostics": {
                    "raw_chars": len(ocr_text),
                    "finish_reason": getattr(output.outputs[0], "finish_reason", None),
                    "has_grounding_tags": "<|ref|>" in ocr_text,
                    "empty_parsed": not any(parsed.values()),
                }
            })

        return {"json": results, "benchmark": benchmark, "model": MODEL,
                "configuration": {**engine_options(), "max_tokens": generation_limit()}, **benchmark}

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)