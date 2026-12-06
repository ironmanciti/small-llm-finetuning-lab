"""Capstone Project 데이터 생성 : KLUE WoS의 첫 고객 발화 -> 문의와 정답 JSON (실습 100).

사용법 :
    python tools/make_capstone_dataset.py        # out/capstone/data에 train · validation · test.jsonl 저장

원본   : KLUE WoS (Wizard of Seoul).  서울 여행 안내 상담 대화.  CC BY-SA 4.0
         load_dataset("klue/klue", "wos")  ->  train 8,000건, validation 1,000건 (대화 단위)
사용   : 대화의 첫 고객 발화(text)와 그 발화까지의 상태(state)만 사용
변환   : state의 "도메인-항목-값" 문자열에서 domain과 4개 항목(지역 · 종류 · 가격대 · 이름)을 꺼내 정답 JSON으로 만듦
제외   : state가 비어 있는 발화(인사, 조건 없는 요청), 도메인이 둘 이상인 발화, 택시 · 지하철 발화, 이름 표기가 문의와 다른 발화
분할   : 원본 train -> train · validation,  원본 validation -> test  (seed 42 고정)
"""
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.capstone import ANY, DOMAINS, FIELDS, SHOTS, SYSTEM, to_json, validate  # noqa: E402
from utils.data import save_jsonl  # noqa: E402

SEED = 42
N_TRAIN, N_VAL, N_TEST = 2000, 100, 100
OUT_DIR = os.path.join("out", "capstone", "data")

# state의 항목 이름 -> 정답 JSON의 필드 이름.  이 밖의 항목(예약 요일, 주차 가능 등)은 사용하지 않음
SLOT_TO_FIELD = {"지역": "area", "종류": "type", "가격대": "price", "이름": "name"}


# ---------------------------------------------------------------- 원본 읽기
def load_wos():
    """Hugging Face에서 KLUE WoS를 내려받아 (원본 train, 원본 validation)을 돌려줌."""
    from datasets import load_dataset

    ds = load_dataset("klue/klue", "wos")
    return ds["train"], ds["validation"]


def first_turn(dialog) -> tuple:
    """대화 한 건에서 첫 고객 발화의 (문장, state)를 꺼냄."""
    turns = dialog["dialogue"]
    # datasets 버전에 따라 차례(turn)의 목록 또는 항목별 목록으로 읽힘
    if isinstance(turns, dict):
        return turns["text"][0].strip(), list(turns["state"][0])
    return turns[0]["text"].strip(), list(turns[0]["state"])


# ---------------------------------------------------------------- 변환
def to_answer(state: list):
    """state 목록 -> 정답 dict.  제외 대상이면 None.

    ["숙소-종류-호텔", "숙소-가격대-dontcare"]
        -> {"domain": "숙소", "area": None, "type": "호텔", "price": "상관없음", "name": None}
    """
    domains = {s.split("-", 2)[0] for s in state}
    # state가 비어 있거나(인사, 조건 없는 요청) 도메인이 둘 이상이면 제외
    if len(domains) != 1:
        return None
    domain = domains.pop()
    # 택시 · 지하철은 제외
    if domain not in DOMAINS:
        return None
    answer = {"domain": domain, "area": None, "type": None, "price": None, "name": None}
    for s in state:
        _, slot, value = s.split("-", 2)
        if slot in SLOT_TO_FIELD:
            # dontcare : 고객이 가리지 않는다고 말한 항목
            answer[SLOT_TO_FIELD[slot]] = ANY if value == "dontcare" else value
    return answer


def exclude_reason(query: str, state: list) -> str:
    """제외하는 이유.  사용하는 발화이면 ""."""
    domains = {s.split("-", 2)[0] for s in state}
    if not state:
        return "state 없음 (인사, 조건 없는 요청)"
    if len(domains) > 1:
        return "도메인이 둘 이상"
    if not domains <= set(DOMAINS):
        return "택시 · 지하철"
    name = to_answer(state)["name"]
    if name is not None and name.replace(" ", "") not in query.replace(" ", ""):
        return "이름 표기가 문의와 다름"
    return ""


def collect(dialogs) -> list:
    """대화 목록 -> 사용하는 (문의, 정답 dict) 목록."""
    pairs = []
    for d in dialogs:
        query, state = first_turn(d)
        if exclude_reason(query, state) == "":
            pairs.append((query, to_answer(state)))
    return pairs


# ---------------------------------------------------------------- 중복 제거
def normalize(text: str) -> str:
    """공백과 문장 부호를 지우고 숫자를 0으로 바꿈.  이 값이 같으면 같은 문의로 봄."""
    text = re.sub(r"[\s\.\,\!\?~]+", "", text)
    return re.sub(r"\d+", "0", text)


def dedup(pairs: list, exclude=()) -> list:
    """정규화한 문의가 같으면 처음 것만 남김.  exclude에 있는 문의(정규화 기준)는 모두 뺌."""
    seen = {normalize(q) for q in exclude}
    out = []
    for q, a in pairs:
        key = normalize(q)
        if key in seen:
            continue
        seen.add(key)
        out.append((q, a))
    return out


# ---------------------------------------------------------------- 분할
def stratified_sample(pairs: list, n: int, rng: random.Random) -> tuple:
    """domain별 비율을 유지해 n건을 뽑음.  (뽑은 것, 나머지)를 돌려줌."""
    groups = {d: [p for p in pairs if p[1]["domain"] == d] for d in DOMAINS}
    quota = {d: round(n * len(g) / len(pairs)) for d, g in groups.items()}
    # 반올림으로 합계가 n과 달라지면 건수가 가장 많은 domain에서 맞춤
    quota[max(groups, key=lambda d: len(groups[d]))] += n - sum(quota.values())
    picked, rest = [], []
    for d in DOMAINS:
        g = groups[d][:]
        rng.shuffle(g)
        picked += g[:quota[d]]
        rest += g[quota[d]:]
    rng.shuffle(picked)
    rng.shuffle(rest)
    return picked, rest


def split(train_pool: list, test_pool: list, rng: random.Random) -> tuple:
    """원본 train에서 validation과 train을, 원본 validation에서 test를 뽑음.  Few-shot 예시는 train에만 넣음."""
    val, rest = stratified_sample(train_pool, N_VAL, rng)
    train = rest[:N_TRAIN] + [(q, a) for q, a in SHOTS]
    rng.shuffle(train)
    test, _ = stratified_sample(test_pool, N_TEST, rng)
    return train, val, test


# ---------------------------------------------------------------- 저장
def make_row(query: str, answer: dict) -> dict:
    """(문의, 정답 dict) -> messages 형식 한 건 (system, user, assistant)."""
    return {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": query},
                         {"role": "assistant", "content": to_json(answer)}]}


def save_all(out_dir: str, train: list, val: list, test: list) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        save_jsonl(os.path.join(out_dir, f"{name}.jsonl"), [make_row(q, a) for q, a in part])


def prepare(wos_train, wos_val, seed: int = SEED) -> tuple:
    """변환 -> 중복 제거 -> 분할을 차례로 실행해 (train, validation, test)를 돌려줌 (실습 100의 3 ~ 5단계)."""
    shot_queries = [q for q, _ in SHOTS]
    # Few-shot 예시와 같은 문의는 빼고, 정규화한 문의가 같으면 하나만 남김
    train_pool = dedup(collect(wos_train), exclude=shot_queries)
    # test 후보에서는 train 후보와 같은 문의도 뺌 (데이터 누수 방지)
    test_pool = dedup(collect(wos_val), exclude=shot_queries + [q for q, _ in train_pool])
    return split(train_pool, test_pool, random.Random(seed))


def build(out_dir: str = OUT_DIR, seed: int = SEED) -> None:
    """원본을 내려받아 out_dir에 세 파일을 저장."""
    wos_train, wos_val = load_wos()
    train, val, test = prepare(wos_train, wos_val, seed)
    for q, a in train + val + test:
        ok, _, reason = validate(to_json(a))
        assert ok, f"스키마 검증 실패 ({reason}) : {q}"
    save_all(out_dir, train, val, test)
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        print(f"{name:10s} {len(part):5d}건  {dict(Counter(a['domain'] for _, a in part))}")
    print("저장 위치 :", out_dir)


if __name__ == "__main__":
    build()
