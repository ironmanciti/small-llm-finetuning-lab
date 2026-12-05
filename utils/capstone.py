"""Capstone Project (실습 100 ~ 130) : 과제 정의, 프롬프트, 스키마 검증, 평가 지표.

본문 실습의 utils/prompt.py · schema.py · metrics.py가 하던 일을 새 과제에 맞게 한 파일에 모음.

과제   : 서울 여행 안내 상담의 첫 고객 문의 -> 5개 필드의 JSON
데이터 : KLUE WoS (CC BY-SA 4.0).  tools/make_capstone_dataset.py가 변환
모델   : MODEL_ID (본문 실습의 Qwen2.5-1.5B-Instruct와 다른 모델)

SYSTEM · SHOTS · build_messages() : 지시문, Few-shot 예시, 프롬프트 구성
validate()                        : 출력 JSON의 스키마 검증
run_condition() · evaluate()      : 응답 생성과 저장, 지표 계산
update_report() · compare_table() : 결과표 기록, 목표값과 비교
error_types() · reason_counts() · field_error_table() · domain_error_table() : 오류 분석
"""
import json
import os
from collections import Counter

import pandas as pd

from .data import load_jsonl, save_jsonl, queries_of
from .generate import chat, chat_batch
from .metrics import INVALID, exact_match, macro_f1, plot_loss  # noqa: F401  (노트북에서 함께 불러 씀)

# ---------------------------------------------------------------- 모델과 저장 위치
MODEL_ID = "kakaocorp/kanana-1.5-2.1b-instruct-2505"


def _allow_head_dim_config():
    """transformers 5.25.0의 LlamaConfig 검사 하나를 뺌 (Kanana 모델을 불러오기 위해 필요).

    LlamaConfig는 hidden_size가 num_attention_heads의 배수인지 검사함.
    Kanana-1.5-2.1B는 hidden_size 1792, num_attention_heads 24이므로 이 검사에 걸려 config를 읽지 못함
    (오류 : The hidden size (1792) is not a multiple of the number of attention heads (24)).
    이 모델은 config에 head_dim을 따로 적어 두고 그 값으로 Attention을 계산하므로, 배수가 아니어도 계산에는 문제가 없음.
    토크나이저도 config를 읽으므로, AutoTokenizer · AutoModelForCausalLM보다 먼저 이 파일을 불러와야 함.
    """
    from transformers import LlamaConfig
    LlamaConfig.__class_validators__ = [v for v in LlamaConfig.__class_validators__
                                        if v.__name__ != "validate_architecture"]


_allow_head_dim_config()

# 본문 실습의 결과(out/data, out/val-eval 등)와 섞이지 않도록 out/capstone 아래에 저장
ROOT = os.path.join("out", "capstone")
DATA_DIR = os.path.join(ROOT, "data")
EVAL_DIR = os.path.join(ROOT, "val-eval")
TEST_DIR = os.path.join(ROOT, "eval-test")
RUN_NAME = "qlora-kanana"
ADAPTER_DIR = os.path.join(ROOT, RUN_NAME)
REPORT = os.path.join(EVAL_DIR, "val_report.csv")

# 응답 JSON은 짧으므로 최대 생성 토큰 수를 본문 실습(200)보다 줄임
MAX_NEW_TOKENS = 128

# ---------------------------------------------------------------- 과제 정의
FIELDS = ["domain", "area", "type", "price", "name"]
DOMAINS = ["관광", "식당", "숙소"]
AREAS = ["서울 중앙", "서울 북쪽", "서울 남쪽", "서울 동쪽", "서울 서쪽"]
PRICES = ["저렴", "적당", "비싼"]
# domain별 type의 허용 값 (KLUE WoS의 표기를 그대로 사용.  예 : 에어비엔비)
TYPES = {
    "관광": ["공원", "박물관", "공연", "즐길거리", "랜드마크", "쇼핑", "여행자 자료", "기타", "놀이공원", "동물원", "교통편"],
    "식당": ["한식당", "양식당", "일식당", "중식당", "베이커리", "분식집", "치킨집", "주점"],
    "숙소": ["게스트 하우스", "호텔", "호스텔", "에어비엔비", "모텔"],
}
# 고객이 가리지 않는다고 말한 항목의 값.  말하지 않은 항목은 null
ANY = "상관없음"

SYSTEM = (
    "당신은 서울 여행 안내 상담 도우미입니다. "
    "고객의 문의를 분석해 아래 필드를 가진 JSON만 출력하세요.\n"
    "- domain : 관광, 식당, 숙소 중 하나\n"
    "- area : 서울 중앙, 서울 북쪽, 서울 남쪽, 서울 동쪽, 서울 서쪽 중 하나\n"
    "- type : 찾는 곳의 종류. domain에 따라 아래 값 중 하나\n"
    f"  관광 : {', '.join(TYPES['관광'])}\n"
    f"  식당 : {', '.join(TYPES['식당'])}\n"
    f"  숙소 : {', '.join(TYPES['숙소'])}\n"
    "- price : 저렴, 적당, 비싼 중 하나\n"
    "- name : 문의에 나온 장소 이름\n"
    "area · type · price는 고객이 가리지 않는다고 말했으면 상관없음, 말하지 않았으면 null. "
    "name은 문의에 없으면 null.\n"
    "JSON 외의 텍스트는 출력하지 마세요."
)


def to_json(obj: dict) -> str:
    """필드 순서를 고정한 JSON 문자열 (한글을 그대로 출력)."""
    return json.dumps({k: obj[k] for k in FIELDS}, ensure_ascii=False)


# Few-shot 예시 3건 : KLUE WoS 원본 train에 있는 발화 (tools/make_capstone_dataset.py가 train에만 넣음)
# 기준 : domain이 서로 다름, 상관없음 · null · name이 있는 예시를 하나씩 포함
SHOTS = [
    ("서울 중앙쪽에 관광지 찾아요. 종류는 암거나 상관없고요.",
     {"domain": "관광", "area": "서울 중앙", "type": "상관없음", "price": None, "name": None}),
    ("서울 여행 왔는데 묵을 숙소를 찾고 있어요. 저렴한 호텔로 알아봐 주시겠어요?",
     {"domain": "숙소", "area": None, "type": "호텔", "price": "저렴", "name": None}),
    ("안녕하세요 꼬끼오꼬꼬라는 식당 가격대하고 지역 좀 알 수 있을까요?",
     {"domain": "식당", "area": None, "type": None, "price": None, "name": "꼬끼오꼬꼬"}),
]


def build_messages(query: str, shots=None) -> list[dict]:
    """추론용 messages.  shots가 있으면 지시문과 문의 사이에 예시를 넣음 (Few-shot)."""
    messages = [{"role": "system", "content": SYSTEM}]
    for q, a in (shots or []):
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": a if isinstance(a, str) else to_json(a)})
    messages.append({"role": "user", "content": query})
    return messages


# ---------------------------------------------------------------- 스키마 검증
def validate(text: str):
    """validate(text) -> (ok, obj, reason).  reason이 "" 이면 통과.

    검사 순서 : JSON 변환 -> 객체 여부 -> 필드 5개 -> 그 밖의 필드 -> domain -> area · price -> type -> name
    JSON 뒤에 다른 글이 이어지면 parse_error:trailing_text (모델이 JSON을 쓴 뒤 응답을 끝내지 못한 경우)
    """
    if not isinstance(text, str):
        return False, None, "parse_error"
    try:
        obj = json.loads(text.strip())
    except json.JSONDecodeError:
        try:
            # 앞부분만 JSON으로 읽히면 JSON 뒤에 글을 덧붙인 것
            json.JSONDecoder().raw_decode(text.strip())
            return False, None, "parse_error:trailing_text"
        except json.JSONDecodeError:
            return False, None, "parse_error"
    if not isinstance(obj, dict):
        return False, None, "not_object"

    for f in FIELDS:
        if f not in obj:
            return False, obj, f"missing_field:{f}"
    for f in obj:
        if f not in FIELDS:
            return False, obj, f"extra_field:{f}"

    if obj["domain"] not in DOMAINS:
        return False, obj, "invalid_value:domain"
    if obj["area"] is not None and obj["area"] not in AREAS + [ANY]:
        return False, obj, "invalid_value:area"
    if obj["price"] is not None and obj["price"] not in PRICES + [ANY]:
        return False, obj, "invalid_value:price"
    # type은 domain에 맞는 값이어야 함 (예 : domain이 식당인데 type이 호텔이면 실패)
    if obj["type"] is not None and obj["type"] not in TYPES[obj["domain"]] + [ANY]:
        return False, obj, "invalid_value:type"
    if obj["name"] is not None and (not isinstance(obj["name"], str) or not obj["name"].strip()):
        return False, obj, "invalid_type:name"
    return True, obj, ""


# ---------------------------------------------------------------- 데이터
def data_file(name: str) -> str:
    """실습 100이 만든 out/capstone/data/{name}.jsonl의 경로.

    파일이 없으면(Kaggle에서 세션이 바뀐 경우 등) 같은 seed로 다시 만듦.  내용은 실습 100의 결과와 같음.
    """
    path = os.path.join(DATA_DIR, f"{name}.jsonl")
    if not os.path.exists(path):
        print(f"{path} 없음 -> tools/make_capstone_dataset.py로 다시 만듦")
        from tools.make_capstone_dataset import build
        build(DATA_DIR)
    print("데이터 :", path)
    return path


def golds_of(rows) -> list[dict]:
    """messages 목록에서 정답 JSON(assistant의 content)을 dict로 꺼냄."""
    return [validate(r["messages"][-1]["content"])[1] for r in rows]


# ---------------------------------------------------------------- 지표
EXTRACT_FIELDS = ["area", "type", "price", "name"]


def _field(preds, name):
    """검증에 실패한 응답은 INVALID로 처리 (빼지 않고 오답으로 계산)."""
    return [p["obj"][name] if p["ok"] else INVALID for p in preds]


def evaluate(preds: list[dict], golds: list[dict]) -> dict:
    assert len(preds) == len(golds), "응답 수와 정답 수가 다름"
    result = {
        "schema_rate": sum(p["ok"] for p in preds) / len(preds),
        "domain_f1": macro_f1([g["domain"] for g in golds], _field(preds, "domain"), DOMAINS),
    }
    for f in EXTRACT_FIELDS:
        result[f"{f}_em"] = exact_match([g[f] for g in golds], _field(preds, f))
    # 다섯 필드가 모두 정답과 같은 응답의 비율
    result["all_em"] = sum(p["ok"] and all(p["obj"][f] == g[f] for f in FIELDS)
                           for p, g in zip(preds, golds)) / len(golds)
    result["avg_in_tokens"] = sum(p["in_tokens"] for p in preds) / len(preds)
    result["avg_sec"] = sum(p["sec"] for p in preds) / len(preds)
    return result


# 성공 기준의 시작값 (높을수록 좋은 지표).  실습 110의 학습 전 결과를 보고 과제에 맞게 고침
TARGETS = {"schema_rate": 0.95, "domain_f1": 0.95, "area_em": 0.90, "type_em": 0.90,
           "price_em": 0.90, "name_em": 0.90, "all_em": 0.75}

METRIC_NAMES = {"schema_rate": "스키마 준수율", "domain_f1": "domain Macro F1",
                "area_em": "area 정확히 일치", "type_em": "type 정확히 일치",
                "price_em": "price 정확히 일치", "name_em": "name 정확히 일치",
                "all_em": "다섯 필드 모두 일치", "avg_in_tokens": "평균 입력 토큰 수",
                "avg_sec": "평균 응답 시간 (초)"}


def update_report(path: str, name: str, preds: list[dict], golds: list[dict]) -> pd.DataFrame:
    """조건 하나의 지표를 결과표 파일에 한 행으로 기록하고, 결과표 전체를 돌려줌.

    파일이 있으면 같은 조건의 행은 새 값으로 바꾸고, 없는 조건은 행을 추가함.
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
def run_condition(name: str, model, tok, shots=None, path=None, out_dir=EVAL_DIR,
                  batch_size=8, max_new_tokens=MAX_NEW_TOKENS) -> list[dict]:
    """문의 전체의 응답을 생성(Greedy)하고 검증 결과와 함께 {out_dir}/preds_{name}.jsonl로 저장.

    path : 문의 파일.  지정하지 않으면 validation
    """
    queries = queries_of(load_jsonl(path or data_file("validation")))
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


def schema_pass_rate(model, tok, queries: list[str], return_outputs=False):
    """문의 목록의 응답을 생성(Greedy)하고 validate()를 통과한 비율을 계산."""
    outputs = [chat(model, tok, build_messages(q), max_new_tokens=MAX_NEW_TOKENS) for q in queries]
    rate = sum(validate(o)[0] for o in outputs) / len(outputs)
    return (rate, outputs) if return_outputs else rate


# ---------------------------------------------------------------- 오류 분석
def error_types(preds: list[dict], golds: list[dict]):
    """오답(필드 중 하나라도 틀린 응답)을 실패 유형 하나로 분류.

    우선순위 : JSON 변환 실패 > 필드 불일치 > 허용 값 밖의 값 > 분류 오류 (domain) > 추출 오류 (area · type · price · name)
      JSON 변환 실패 : JSON이 아니거나 객체가 아님.  JSON 뒤에 글을 덧붙인 경우 포함 (reason으로 구분)
      필드 불일치    : 필드 5개 중 일부가 없거나, 그 밖의 필드를 추가함
    돌려주는 값 : (유형별 건수 DataFrame, 오답 목록 DataFrame)
    """
    rows = []
    for p, g in zip(preds, golds):
        if not p["ok"]:
            if p["reason"].startswith("parse_error") or p["reason"] == "not_object":
                kind = "JSON 변환 실패"
            elif p["reason"].startswith(("missing_field", "extra_field")):
                kind = "필드 불일치"
            else:
                kind = "허용 값 밖의 값"
        elif p["obj"]["domain"] != g["domain"]:
            kind = "분류 오류"
        elif any(p["obj"][f] != g[f] for f in EXTRACT_FIELDS):
            kind = "추출 오류"
        else:
            continue
        rows.append({"type": kind, "query": p["query"], "raw": p["raw"], "reason": p["reason"],
                     "gold": to_json(g)})
    detail = pd.DataFrame(rows, columns=["type", "query", "raw", "reason", "gold"])
    order = ["JSON 변환 실패", "필드 불일치", "허용 값 밖의 값", "분류 오류", "추출 오류"]
    counts = Counter(detail["type"]) if len(detail) else Counter()
    summary = pd.DataFrame({"type": order, "count": [counts.get(k, 0) for k in order]})
    return summary, detail


def reason_counts(preds: list[dict]) -> pd.Series:
    """검증에 실패한 응답의 실패 이유(validate()의 reason)별 건수."""
    return pd.Series(Counter(p["reason"] for p in preds if not p["ok"]), dtype=int).sort_values(ascending=False)


def field_error_table(preds: list[dict], golds: list[dict]) -> pd.DataFrame:
    """필드별 오류를 세 가지로 나눠 「분자 / 분모」로 집계.  검증에 실패한 응답은 「검증 실패」에만 셈.

    지어냄  : 고객이 말하지 않은 항목(정답이 null)에 값을 채움      (분모 : 정답이 null인 문의)
    누락    : 고객이 말한 항목(정답이 값)을 null로 둠               (분모 : 정답이 값인 문의)
    다른 값 : 고객이 말한 항목에 정답과 다른 값을 채움              (분모 : 정답이 값인 문의)
    """
    n_fail = sum(not p["ok"] for p in preds)
    rows = []
    for f in EXTRACT_FIELDS:
        ok = [(p["obj"][f], g[f]) for p, g in zip(preds, golds) if p["ok"]]
        n_null = sum(g[f] is None for g in golds)
        n_value = len(golds) - n_null
        rows.append({"field": f,
                     "지어냄": f"{sum(g is None and p is not None for p, g in ok)} / {n_null}",
                     "누락": f"{sum(g is not None and p is None for p, g in ok)} / {n_value}",
                     "다른 값": f"{sum(g is not None and p is not None and p != g for p, g in ok)} / {n_value}",
                     "검증 실패": f"{n_fail} / {len(preds)}"})
    return pd.DataFrame(rows).set_index("field")


def domain_error_table(preds: list[dict], golds: list[dict], train_golds: list[dict]) -> pd.DataFrame:
    """domain별 train 건수, 평가 건수, 오답 수, 오답률.  오답 : 검증 실패 또는 필드 중 하나라도 틀림."""
    def wrong(p, g):
        return (not p["ok"]) or any(p["obj"][f] != g[f] for f in FIELDS)
    n_train = Counter(g["domain"] for g in train_golds)
    rows = []
    for d in DOMAINS:
        idx = [i for i, g in enumerate(golds) if g["domain"] == d]
        n_wrong = sum(wrong(preds[i], golds[i]) for i in idx)
        rows.append({"domain": d, "train 건수": n_train[d], "평가 건수": len(idx),
                     "오답 수": n_wrong, "오답률": round(n_wrong / len(idx), 2) if idx else None})
    return pd.DataFrame(rows).set_index("domain")


def find_adapter(path: str = ADAPTER_DIR) -> str:
    """Adapter 폴더(adapter_config.json이 있는 폴더)의 경로.  Kaggle은 Add Input으로 추가한 출력에서도 찾음."""
    if not os.path.exists(os.path.join(path, "adapter_config.json")):
        import glob
        found = glob.glob(f"/kaggle/input/**/{os.path.basename(path)}/adapter_config.json", recursive=True)
        if found:
            path = os.path.dirname(found[0])
    if not os.path.exists(os.path.join(path, "adapter_config.json")):
        raise FileNotFoundError(
            f"{path}에 Adapter가 없음.  실습 120을 먼저 실행.  "
            "Kaggle은 실습 120 노트북을 Save Version 한 뒤, 오른쪽 패널 Input → Add Input으로 추가")
    print("Adapter :", path, sorted(os.listdir(path)))
    return path
