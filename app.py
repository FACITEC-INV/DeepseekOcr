from inference_config import MODEL, engine_options, generation_limit

# -----------------------------
# ocr_run.py
# -----------------------------
from vllm import LLM, SamplingParams
from vllm.model_executor.models.deepseek_ocr import NGramPerReqLogitsProcessor
from PIL import Image
from ci_parser import CIParser

# -----------------------------
# 🔹 Inicializar modelos
# -----------------------------
# DeepSeek OCR 2
llm = LLM(
    model=MODEL,
    **engine_options(),
    enable_prefix_caching=False,
    mm_processor_cache_gb=0,
    logits_processors=[NGramPerReqLogitsProcessor]
)

# CIParser con Llama CPU
parser = CIParser()

# -----------------------------
# 🔹 Preparar imagen y prompt
# -----------------------------
image_path = "input2/m02.jpg"
image_1 = Image.open(image_path).convert("RGB")

prompt = "<image>\n<|grounding|>Convert the document to markdown."
model_input = [
    {
        "prompt": prompt,
        "multi_modal_data": {"image": image_1}
    }
]

sampling_param = SamplingParams(
    temperature=0.0,
    max_tokens=generation_limit(),
    extra_args=dict(
        ngram_size=30,
        window_size=90,
        whitelist_token_ids={128821, 128822},  # whitelist: <td>, </td>
    ),
    skip_special_tokens=False,
)

# -----------------------------
# 🔹 Ejecutar OCR
# -----------------------------
try:
    model_outputs = llm.generate(model_input, sampling_param)
except Exception as e:
    print(f"Error generando OCR: {e}")
    model_outputs = []

# -----------------------------
# 🔹 Parsear resultados
# -----------------------------
all_results = []

for output in model_outputs:
    # extraer texto OCR
    ocr_text = output.outputs[0].text

    # parsear usando CIParser
    parsed = parser.parse(ocr_text)
    all_results.append({"raw": ocr_text, "parsed": parsed})

# -----------------------------
# 🔹 Mostrar resultados estructurados
# -----------------------------
for idx, person in enumerate(all_results, start=1):
    print(f"\n--- Persona {idx} ---")
    for k, v in person.items():
        print(f"{k}: {v}")

# -----------------------------
# 🔹 Cerrar modelos
# -----------------------------
llm.shutdown()
parser.close()