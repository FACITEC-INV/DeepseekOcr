"""Configuration for sequential OCR on one GPU. No model is loaded here."""
import os

MODEL = "deepseek-ai/DeepSeek-OCR-2"


def engine_options():
    fraction = float(os.environ.get("DEEPSEEK_GPU_MEMORY_UTILIZATION", "0.85"))
    sequences = int(os.environ.get("DEEPSEEK_MAX_NUM_SEQS", "1"))
    if not 0 < fraction <= 1 or sequences < 1:
        raise ValueError("Invalid DEEPSEEK_GPU_MEMORY_UTILIZATION or DEEPSEEK_MAX_NUM_SEQS")
    return {"tensor_parallel_size": 1, "max_num_seqs": sequences,
            "gpu_memory_utilization": fraction, "limit_mm_per_prompt": {"image": 1}}


def generation_limit():
    tokens = int(os.environ.get("DEEPSEEK_MAX_TOKENS", "8192"))
    if tokens < 1:
        raise ValueError("DEEPSEEK_MAX_TOKENS must be positive")
    return tokens
