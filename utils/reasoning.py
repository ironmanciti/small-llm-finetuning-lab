"""실습 A40의 제공 코드 : 풀이 과정과 답변 분리, 두 모델의 응답 비교."""
import pandas as pd

from .generate import chat_info

# 「증류 (Distillation) 모델」 슬라이드의 설정
REASONING_GEN = dict(do_sample=True, temperature=0.6, top_p=0.95, max_new_tokens=1024)
INSTRUCT_GEN = dict(do_sample=False, max_new_tokens=1024)


def split_think(text: str):
    """응답 문자열을 (풀이 과정, 답변)으로 나눔.

    DeepSeek-R1-Distill의 Chat Template은 응답 시작 부분에 "<think>\\n"을 미리 넣어 두므로,
    생성된 문자열에는 "<think>" 없이 "</think>"만 나타날 수 있음.  두 경우 모두 처리.
    </think>가 없으면 풀이 과정은 빈 문자열.
    """
    if "</think>" not in text:
        return "", text.strip()
    thinking, answer = text.split("</think>", 1)
    thinking = thinking.replace("<think>", "", 1)
    return thinking.strip(), answer.strip()


def reasoning_messages(problem: str) -> list[dict]:
    """Reasoning 모델 : system 프롬프트 없이 지시를 user 메시지에 넣음."""
    return [{"role": "user", "content": problem + "\n풀이 과정을 적고, 마지막 줄에 답만 쓰세요."}]


def instruct_messages(problem: str) -> list[dict]:
    return [{"role": "user", "content": problem}]


def run_compare(problems: list[str], models: dict) -> pd.DataFrame:
    """models = {"Instruct": (model, tok), "Reasoning": (model, tok)}

    문제마다 두 모델의 응답을 생성하고 생성 토큰 수, 풀이 과정의 토큰 수와 비율, 응답 시간을 표로 정리.
    """
    rows = []
    for p in problems:
        for name, (model, tok) in models.items():
            if name.lower().startswith("reason"):
                info = chat_info(model, tok, reasoning_messages(p), **REASONING_GEN)
            else:
                info = chat_info(model, tok, instruct_messages(p), **INSTRUCT_GEN)
            thinking, answer = split_think(info["text"])
            n_think = len(tok(thinking, add_special_tokens=False)["input_ids"]) if thinking else 0
            rows.append({
                "problem": p[:20] + "…", "model": name,
                "out_tokens": info["out_tokens"], "think_tokens": n_think,
                "think_ratio": round(n_think / max(info["out_tokens"], 1), 2),
                "sec": round(info["sec"], 1), "answer": answer[-80:],
            })
    return pd.DataFrame(rows)
