"""평가 지표와 평가 절차 (「평가 지표」, 「평가 절차」 슬라이드).

predict()        : 문의 한 건 처리  (build_messages -> chat -> validate)
run_condition()  : test 문의 전체에 대해 응답을 생성하고 파일로 저장
evaluate()       : 저장한 응답과 정답으로 지표를 계산
update_report()  : 조건 하나의 지표를 결과표 파일(csv)에 한 행으로 기록
compare_table()  : 결과표를 성공 기준표의 목표값과 나란히 놓고 도달 여부를 표시
hallucination_report() : 가짜 주문번호, 파싱 실패, 정확한 추출, 확약 후보를 분자 / 분모로 집계
category_error_table() : 유형별 학습 건수와 오답 수를 나란히 놓음 (오류 원인 진단)
"""
import os
import re
from collections import Counter

import pandas as pd
from sklearn.metrics import f1_score

from .data import load_jsonl, save_jsonl, queries_of, golds_of, data_file
from .generate import chat, chat_info, chat_batch
from .prompt import CATEGORIES, SENTIMENTS, build_messages
from .schema import validate


# ---------------------------------------------------------------- 지표
# 검증에 실패한 응답의 값.  어떤 정답과도 같지 않으므로 오답으로 계산됨
INVALID = "__invalid__"


def _field(preds, name):
    """검증에 실패한 응답은 INVALID로 처리 (빼지 않고 오답으로 계산).

    None으로 바꾸면 정답이 null인 문의(주문번호 없음 등)에서 파싱 실패가 정답으로 계산됨
    (「파싱 실패와 실제 null 구별」 슬라이드).
    """
    return [p["obj"][name] if p["ok"] else INVALID for p in preds]


def macro_f1(golds: list, preds: list, labels: list) -> float:
    """범주별 F1의 단순 평균.  허용 값 밖이거나 파싱에 실패한 예측은 오답."""
    preds = [p if p in labels else "__invalid__" for p in preds]
    return float(f1_score(golds, preds, labels=labels, average="macro", zero_division=0))


def exact_match(golds: list, preds: list) -> float:
    """정확히 일치하는 비율.  null(None)도 맞아야 정답."""
    return sum(g == p for g, p in zip(golds, preds)) / len(golds)


def evaluate(preds: list[dict], golds: list[dict]) -> dict:
    assert len(preds) == len(golds), "응답 수와 정답 수가 다름"
    return {
        "schema_rate": sum(p["ok"] for p in preds) / len(preds),
        "category_f1": macro_f1([g["category"] for g in golds], _field(preds, "category"), CATEGORIES),
        "sentiment_f1": macro_f1([g["sentiment"] for g in golds], _field(preds, "sentiment"), SENTIMENTS),
        "order_id_em": exact_match([g["order_id"] for g in golds], _field(preds, "order_id")),
        "product_em": exact_match([g["product"] for g in golds], _field(preds, "product")),
        "avg_in_tokens": sum(p["in_tokens"] for p in preds) / len(preds),
        "avg_sec": sum(p["sec"] for p in preds) / len(preds),
    }


# ---------------------------------------------------------------- 결과표
# 「미세조정 성공 기준표」 슬라이드의 목표값 (높을수록 좋은 지표)
TARGETS = {"schema_rate": 0.95, "category_f1": 0.85, "sentiment_f1": 0.80,
           "order_id_em": 0.95, "product_em": 0.90}

# 결과표에 표시할 지표 이름
METRIC_NAMES = {"schema_rate": "스키마 준수율", "category_f1": "category Macro F1",
                "sentiment_f1": "sentiment Macro F1", "order_id_em": "order_id 정확히 일치",
                "product_em": "product 정확히 일치", "avg_in_tokens": "평균 입력 토큰 수",
                "avg_sec": "평균 응답 시간 (초)", "quality": "응답 품질 (6점 만점)"}


def update_report(path: str, name: str, preds: list[dict], golds: list[dict]) -> pd.DataFrame:
    """조건 하나의 지표를 결과표 파일에 한 행으로 기록하고, 결과표 전체를 돌려줌.

    파일이 있으면 읽어서 같은 조건의 행은 새 값으로 바꾸고, 없는 조건은 행을 추가함.
    실습 050(학습 전 Zero-shot · Few-shot)과 실습 070(학습 후 QLoRA SFT)이 같은 파일에 기록.
    """
    row = pd.DataFrame([{"condition": name, **evaluate(preds, golds)}]).set_index("condition")
    if os.path.exists(path):
        report = pd.read_csv(path, index_col="condition", encoding="utf-8-sig")
        if name in report.index:
            report.loc[name, row.columns] = row.loc[name]
        else:
            report = pd.concat([report, row])
    else:
        report = row
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    report.round(3).to_csv(path, encoding="utf-8-sig")
    print(f"[{name}] 결과표에 기록 -> {path}   (조건 : {', '.join(report.index)})")
    return report.round(3)


def compare_table(report: pd.DataFrame, targets: dict = TARGETS) -> pd.DataFrame:
    """지표를 행, 조건을 열로 놓고 목표값 열을 붙임.  목표값에 도달한 값 뒤에 ✓를 붙임."""
    rows = []
    for key in report.columns:
        row = {"지표": METRIC_NAMES.get(key, key)}
        for cond in report.index:
            v = report.loc[cond, key]
            if key in targets:
                row[cond] = f"{v:.3f} ✓" if v >= targets[key] else f"{v:.3f}"
            else:
                row[cond] = f"{v:.2f}"
        row["목표값"] = f"{targets[key]:.2f} 이상" if key in targets else "-"
        rows.append(row)
    return pd.DataFrame(rows).set_index("지표")


# ---------------------------------------------------------------- 평가 절차
def predict(model, tok, query: str, shots=None, max_new_tokens=200) -> dict:
    """문의 한 건 처리 : 프롬프트 구성 -> 응답 생성 (Greedy) -> 변환과 검증 -> 기록 한 건."""
    info = chat_info(model, tok, build_messages(query, shots), max_new_tokens=max_new_tokens)
    ok, obj, reason = validate(info["text"])
    return {"query": query, "raw": info["text"], "ok": ok, "obj": obj, "reason": reason,
            "sec": info["sec"], "in_tokens": info["in_tokens"]}


def run_condition(name: str, model, tok, shots=None, test_path=None,
                  out_dir="out", batch_size=8, max_new_tokens=200) -> list[dict]:
    """test 문의 전체의 응답을 생성해 out/preds_{name}.jsonl로 저장.

    batch_size > 1 이면 여러 문의를 묶어서 생성 (시간 단축).  batch_size=1 이면 predict()를 한 건씩 실행.
    """
    rows = load_jsonl(test_path or data_file("test"))
    queries = queries_of(rows)
    if batch_size == 1:
        preds = [predict(model, tok, q, shots, max_new_tokens) for q in queries]
    else:
        outs = chat_batch(model, tok, [build_messages(q, shots) for q in queries],
                          batch_size=batch_size, max_new_tokens=max_new_tokens)
        preds = []
        for q, o in zip(queries, outs):
            ok, obj, reason = validate(o["text"])
            preds.append({"query": q, "raw": o["text"], "ok": ok, "obj": obj, "reason": reason,
                          "sec": o["sec"], "in_tokens": o["in_tokens"]})
    os.makedirs(out_dir, exist_ok=True)
    save_jsonl(os.path.join(out_dir, f"preds_{name}.jsonl"), preds)
    print(f"[{name}] {len(preds)}건 저장 -> {out_dir}/preds_{name}.jsonl   "
          f"스키마 준수율 {sum(p['ok'] for p in preds) / len(preds):.2f}")
    return preds


def error_types(preds: list[dict], golds: list[dict]):
    """오답(필드 중 하나라도 틀린 응답)을 실패 유형 하나로 분류.

    우선순위 : JSON 변환 실패 > 허용 값 밖의 값 > 분류 오류 > 추출 오류
    돌려주는 값 : (유형별 건수 DataFrame, 오답 목록 DataFrame)
    """
    rows = []
    for p, g in zip(preds, golds):
        if not p["ok"]:
            kind = "JSON 변환 실패" if p["reason"] in ("parse_error", "not_object") else "허용 값 밖의 값"
        elif p["obj"]["category"] != g["category"] or p["obj"]["sentiment"] != g["sentiment"]:
            kind = "분류 오류"
        elif p["obj"]["order_id"] != g["order_id"] or p["obj"]["product"] != g["product"]:
            kind = "추출 오류"
        else:
            continue
        rows.append({"type": kind, "query": p["query"], "raw": p["raw"], "reason": p["reason"],
                     "gold": g})
    detail = pd.DataFrame(rows, columns=["type", "query", "raw", "reason", "gold"])
    order = ["JSON 변환 실패", "허용 값 밖의 값", "분류 오류", "추출 오류"]
    counts = Counter(detail["type"]) if len(detail) else Counter()
    summary = pd.DataFrame({"type": order, "count": [counts.get(k, 0) for k in order]})
    return summary, detail


def schema_pass_rate(model, tok, queries: list[str], return_outputs=False):
    """문의 목록의 응답을 생성(Greedy)하고 validate()를 통과한 비율을 계산."""
    outputs = [chat(model, tok, build_messages(q)) for q in queries]
    rate = sum(validate(o)[0] for o in outputs) / len(outputs)
    return (rate, outputs) if return_outputs else rate


# ---------------------------------------------------------------- 학습 곡선
def plot_loss(log_history: list[dict], title="loss"):
    """trainer.state.log_history에서 train loss와 validation loss를 한 그래프에 그림."""
    import matplotlib.pyplot as plt

    tr = [(h["step"], h["loss"]) for h in log_history if "loss" in h]
    ev = [(h["step"], h["eval_loss"]) for h in log_history if "eval_loss" in h]
    plt.figure(figsize=(7, 4))
    if tr:
        plt.plot(*zip(*tr), label="train")
    if ev:
        plt.plot(*zip(*ev), marker="o", label="validation")
    plt.xlabel("step"); plt.ylabel("loss"); plt.title(title); plt.legend(); plt.grid(alpha=0.3)
    plt.show()


# ---------------------------------------------------------------- 환각 집계와 오류 원인 진단
# 날짜 · 기한 · 처리 완료를 단정하는 표현.  후보를 찾을 뿐이므로 사람이 읽고 판정
PROMISE = re.compile(r"오늘|내일|모레|\d+\s*일\s*(안|이내|내)|\d+\s*시간\s*(안|이내|내)|까지\s*(도착|배송|처리|환불)|처리했습니다|완료했습니다")


def promise_candidates(preds: list[dict]) -> list[tuple]:
    """검증에 성공한 응답 중 response에 확약 표현이 있는 (문의, response) 목록."""
    return [(p["query"], p["obj"]["response"]) for p in preds
            if p["ok"] and PROMISE.search(p["obj"]["response"] or "")]


def hallucination_report(preds: list[dict], golds: list[dict]) -> dict:
    """가짜 번호 생성, 파싱 실패, 정확한 추출, 확약 후보를 「분자 / 분모」 문자열로 돌려줌."""
    no_id = [p for p, g in zip(preds, golds) if g["order_id"] is None]
    has_id = [(p, g) for p, g in zip(preds, golds) if g["order_id"] is not None]
    return {
        "가짜 번호 생성 (번호 없는 문의)": f'{sum(p["ok"] and p["obj"]["order_id"] is not None for p in no_id)} / {len(no_id)}',
        "파싱 실패 (번호 없는 문의)": f'{sum(not p["ok"] for p in no_id)} / {len(no_id)}',
        "정확한 추출 (번호 있는 문의)": f'{sum(p["ok"] and p["obj"]["order_id"] == g["order_id"] for p, g in has_id)} / {len(has_id)}',
        "확약 후보 (사람이 판정)": f"{len(promise_candidates(preds))} / {len(preds)}",
    }


def category_error_table(preds: list[dict], golds: list[dict], train_golds: list[dict]) -> pd.DataFrame:
    """category별 train 건수, validation 건수, 오답 수, 오답률.  오답 : 검증 실패 또는 필드 중 하나라도 틀림."""
    def wrong(p, g):
        return (not p["ok"]) or any(p["obj"][k] != g[k] for k in ("category", "sentiment", "order_id", "product"))
    n_train = Counter(g["category"] for g in train_golds)
    rows = []
    for c in CATEGORIES:
        idx = [i for i, g in enumerate(golds) if g["category"] == c]
        n_wrong = sum(wrong(preds[i], golds[i]) for i in idx)
        rows.append({"category": c, "train 건수": n_train[c], "validation 건수": len(idx),
                     "오답 수": n_wrong, "오답률": round(n_wrong / len(idx), 2) if idx else None})
    return pd.DataFrame(rows).set_index("category")


__all__ = ["macro_f1", "exact_match", "evaluate", "update_report", "compare_table", "TARGETS",
           "predict", "run_condition", "error_types",
           "schema_pass_rate", "plot_loss", "golds_of",
           "INVALID", "PROMISE", "promise_candidates", "hallucination_report", "category_error_table"]
