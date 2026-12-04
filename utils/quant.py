"""모델 로딩(16비트 · 4비트)과 양자화 확인 (실습 040 · 070 · 080 · 090)."""
import gc
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .generate import chat_info
from .prompt import build_messages


def default_dtype():
    """T4는 FP16, BF16을 지원하는 GPU(L4 · A100)는 BF16.

    is_bf16_supported()는 T4에서도 True(에뮬레이션)를 반환하므로 Compute Capability로 판단 (8.0 이상).
    """
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def bnb_4bit_config(dtype=None) -> BitsAndBytesConfig:
    """「BitsAndBytesConfig」 슬라이드의 설정."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype or default_dtype(),
    )


def load_model(model_id: str, mode: str = "16bit", dtype=None, prepare: bool = False):
    """모델과 토크나이저를 불러옴.

    mode    : "16bit" (FP16 / BF16) 또는 "4bit" (NF4 + Double Quantization)
    prepare : True이면 prepare_model_for_kbit_training()을 적용.
              실습 070에서 학습할 때와 같은 정밀도로 맞추기 위해 실습 080 · 090에서 사용
              (4비트로 저장되지 않은 임베딩 · RMSNorm 등을 FP32로 바꿈)
    """
    dtype = dtype or default_dtype()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if mode == "4bit":
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb_4bit_config(dtype), dtype=dtype, device_map="auto")
    elif mode == "16bit":
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto")
    else:
        raise ValueError('mode는 "16bit" 또는 "4bit"')
    if prepare:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model.eval()
    return model, tok


def free():
    """GPU 메모리 정리.  먼저 del model 로 변수를 지운 뒤 호출."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def footprint_table(models: dict) -> pd.DataFrame:
    """{"16bit": model, "4bit": model} -> 가중치 메모리(GB) 표."""
    rows = []
    for name, m in models.items():
        n = m.num_parameters()
        gb = m.get_memory_footprint() / 1e9
        rows.append({"format": name, "params": n, "memory_GB": round(gb, 3),
                     "bytes_per_param": round(gb * 1e9 / n, 3)})
    df = pd.DataFrame(rows)
    if "16bit" in models:
        base = df.loc[df["format"] == "16bit", "memory_GB"].iloc[0]
        df["ratio_to_16bit"] = (df["memory_GB"] / base).round(3)
    return df


def list_quantized_modules(model):
    """4비트로 저장된 층과 그대로인 층을 나눔.

    quantized     : bitsandbytes의 Linear4bit (Decoder Block 안의 Linear 7종)
    not_quantized : 파라미터를 직접 가진 나머지 모듈 (임베딩, RMSNorm, LM Head 등)
    """
    import bitsandbytes as bnb

    quantized, not_quantized = [], []
    for name, mod in model.named_modules():
        if isinstance(mod, bnb.nn.Linear4bit):
            quantized.append((name, type(mod).__name__))
        elif len(list(mod.parameters(recurse=False))) > 0:
            p = next(mod.parameters(recurse=False))
            not_quantized.append((name, type(mod).__name__, str(p.dtype)))
    return quantized, not_quantized


def compare_formats(models: dict, tok, queries: list[str], max_new_tokens=200) -> pd.DataFrame:
    """같은 문의를 형식별 모델로 생성하고 응답과 생성 시간을 비교 (Greedy).

    첫 생성에는 GPU 준비 시간이 들어가므로, 형식마다 짧게 한 번 미리 생성한 뒤 측정함.
    속도는 출력 길이와 관계없는 tokens_per_sec으로 비교.
    """
    for m in models.values():
        chat_info(m, tok, build_messages(queries[0]), max_new_tokens=8)
    rows = []
    for q in queries:
        for name, m in models.items():
            info = chat_info(m, tok, build_messages(q), max_new_tokens=max_new_tokens)
            rows.append({"query": q, "format": name, "response": info["text"],
                         "out_tokens": info["out_tokens"], "sec": round(info["sec"], 2),
                         "tokens_per_sec": round(info["out_tokens"] / info["sec"], 1)})
    return pd.DataFrame(rows)
