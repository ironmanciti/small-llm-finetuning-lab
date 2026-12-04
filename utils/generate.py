"""응답 생성 함수.  실습 050의 문제 5에서 작성하는 chat()의 완성본.

호출 형태 :  chat(model, tok, build_messages(q))
"""
import time

import torch


def _gen_defaults(tok, gen_kwargs: dict) -> dict:
    kw = dict(max_new_tokens=200, do_sample=False, use_cache=True)
    kw.update(gen_kwargs)
    if not kw["do_sample"]:
        # Greedy일 때 모델의 기본 샘플링 설정(temperature 등)을 끔.  경고 메시지를 막음
        kw.update(temperature=None, top_p=None, top_k=None)
    kw.setdefault("pad_token_id", tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    return kw


@torch.no_grad()
def chat(model, tok, messages, **gen_kwargs) -> str:
    """messages를 받아 모델의 응답 문자열을 돌려줌.

    - Chat Template을 적용하고 add_generation_prompt=True로 응답 시작 표시를 붙임
    - 입력 프롬프트를 제외한 새 토큰만 디코딩
    - 기본값 : Greedy (do_sample=False), 최대 200 토큰
    """
    return chat_info(model, tok, messages, **gen_kwargs)["text"]


@torch.no_grad()
def chat_info(model, tok, messages, **gen_kwargs) -> dict:
    """chat()과 같고, 입력 토큰 수 · 생성 토큰 수 · 응답 시간을 함께 돌려줌."""
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    n_in = inputs["input_ids"].shape[1]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    out = model.generate(**inputs, **_gen_defaults(tok, gen_kwargs))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    sec = time.time() - t0

    new_ids = out[0, n_in:]
    return {"text": tok.decode(new_ids, skip_special_tokens=True).strip(),
            "in_tokens": n_in, "out_tokens": int(new_ids.shape[0]), "sec": sec}


@torch.no_grad()
def chat_batch(model, tok, messages_list, batch_size=8, **gen_kwargs) -> list[dict]:
    """여러 messages를 묶어서 생성 (평가 시간을 줄이기 위해 사용).

    왼쪽 패딩으로 길이를 맞춤.  sec는 배치 처리 시간을 배치 크기로 나눈 값.
    """
    side = tok.padding_side
    tok.padding_side = "left"
    kw = _gen_defaults(tok, gen_kwargs)
    results = []
    try:
        for i in range(0, len(messages_list), batch_size):
            chunk = messages_list[i:i + batch_size]
            texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in chunk]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            n_in = enc["attention_mask"].sum(dim=1).tolist()

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            out = model.generate(**enc, **kw)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            sec = (time.time() - t0) / len(chunk)

            new = out[:, enc["input_ids"].shape[1]:]
            for j in range(len(chunk)):
                results.append({"text": tok.decode(new[j], skip_special_tokens=True).strip(),
                                "in_tokens": int(n_in[j]), "sec": sec})
    finally:
        tok.padding_side = side
    return results
