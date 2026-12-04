"""학습 데이터 읽기, 토큰 수 계산, Label Masking."""
import json
import os

from .schema import validate


def data_file(name: str) -> str:
    """학습 · 평가 데이터 파일(train · validation · test)의 경로.

    실습 020이 만든 out/data/{name}.jsonl이 있으면 그 파일, 없으면 저장소의 data/{name}.jsonl.
    seed 42로 만들었으면 두 파일의 내용은 같음.
    """
    own = os.path.join("out", "data", f"{name}.jsonl")
    path = own if os.path.exists(own) else os.path.join("data", f"{name}.jsonl")
    print("데이터 :", path)
    return path


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: str, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def queries_of(rows) -> list[str]:
    """messages 목록에서 고객 문의(user의 content)만 꺼냄."""
    return [next(m["content"] for m in r["messages"] if m["role"] == "user") for r in rows]


def golds_of(rows) -> list[dict]:
    """messages 목록에서 정답 JSON(assistant의 content)을 dict로 꺼냄."""
    return [validate(r["messages"][-1]["content"])[1] for r in rows]


def token_lengths(tok, rows) -> list[int]:
    """학습용 문자열(응답 포함)의 토큰 수."""
    lengths = []
    for r in rows:
        text = tok.apply_chat_template(r["messages"], tokenize=False)
        lengths.append(len(tok(text, add_special_tokens=False)["input_ids"]))
    return lengths


def mask_labels(tok, messages, max_length=None) -> dict:
    """응답 구간만 정답으로 남기고 나머지 labels를 -100으로 채움.

    prompt : 추론용 문자열  (마지막 assistant 응답을 빼고 add_generation_prompt=True)
    full   : 학습용 문자열  (응답 포함)
    full은 prompt로 시작하므로, prompt 길이까지를 -100으로 채움.
    응답 끝의 종료 토큰(<|im_end|>)까지 학습하고, 그 뒤의 줄바꿈은 학습하지 않음.
    """
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    assert full.startswith(prompt), "학습용 문자열이 추론용 문자열로 시작하지 않음"

    completion = full[len(prompt):]
    end_tok = "<|im_end|>"
    cut = completion.find(end_tok)
    trained = completion[:cut + len(end_tok)] if cut >= 0 else completion
    rest = completion[len(trained):]

    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(trained, add_special_tokens=False)["input_ids"]
    r_ids = tok(rest, add_special_tokens=False)["input_ids"] if rest else []

    input_ids = p_ids + c_ids + r_ids
    labels = [-100] * len(p_ids) + c_ids + [-100] * len(r_ids)
    if max_length is not None:
        input_ids, labels = input_ids[:max_length], labels[:max_length]
    return {"input_ids": input_ids, "labels": labels}
