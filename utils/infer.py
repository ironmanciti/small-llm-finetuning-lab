"""실습 110의 결과물 : 문의 문자열을 받아 검증된 dict를 돌려주는 응답 함수.

    from utils.infer import load, answer
    load("Qwen/Qwen3-4B-Instruct-2507", "out/qlora-qwen3")
    answer("주문번호 A1234로 산 무선 이어폰이 일주일째 안 와요.")
    # -> {"category": "배송 문의", "order_id": "A1234", ...}   검증에 실패하면 None

순서 : build_messages() -> chat() -> validate()  (「평가 절차」 슬라이드의 문의 한 건 처리와 같음)
"""
from .generate import chat
from .prompt import build_messages
from .schema import validate

_model, _tok = None, None


def load(model_id: str, adapter_path: str):
    """기반 모델을 4비트로 불러오고 Adapter를 붙임 (학습 때와 같은 설정)."""
    global _model, _tok
    from peft import PeftModel
    from .quant import load_model

    base, tok = load_model(model_id, "4bit", prepare=True)
    _model = PeftModel.from_pretrained(base, adapter_path)
    _model.eval()
    _tok = tok
    return _model, _tok


def answer(query: str, model=None, tok=None):
    """검증을 통과하면 dict, 실패하면 None."""
    model, tok = model or _model, tok or _tok
    assert model is not None, "먼저 load()로 모델을 불러옴"
    text = chat(model, tok, build_messages(query))
    ok, obj, _ = validate(text)
    return obj if ok else None
