"""지시문(SYSTEM), Few-shot 예시(SHOTS), 프롬프트 구성 함수.

과정 전체에서 이 파일의 지시문과 예시를 고정해서 사용함.
학습(실습 060 · 070)과 평가(실습 090) · 추론(실습 080)이 모두 같은 지시문을 사용해야 함.
"""
import json

CATEGORIES = ["배송 문의", "교환/반품", "결제/환불", "상품 문의", "계정/회원", "기타"]
SENTIMENTS = ["긍정", "중립", "불만"]
FIELDS = ["category", "order_id", "product", "sentiment", "response"]

SYSTEM = (
    "당신은 쇼핑몰 고객 상담 도우미입니다. "
    "고객 문의를 분석해 아래 필드를 가진 JSON만 출력하세요.\n"
    "- category : 배송 문의, 교환/반품, 결제/환불, 상품 문의, 계정/회원, 기타 중 하나\n"
    "- order_id : 문의에 나온 주문번호. 없으면 null\n"
    "- product : 문의에 나온 상품명. 없으면 null\n"
    "- sentiment : 긍정, 중립, 불만 중 하나\n"
    "- response : 상담 정책에 맞는 1~2문장의 응답. 확인되지 않은 도착일이나 처리 결과는 약속하지 않음\n"
    "JSON 외의 텍스트는 출력하지 마세요."
)


def to_json(obj: dict) -> str:
    """필드 순서를 고정한 JSON 문자열 (한글을 그대로 출력)."""
    return json.dumps({k: obj[k] for k in FIELDS}, ensure_ascii=False)


# Few-shot 예시 3건 : train.jsonl에 들어 있는 샘플 (tools/make_dataset.py가 train에 넣음)
# 기준 : category가 서로 다름, order_id가 null인 예시 포함, 모든 문의에 같은 예시 사용
SHOTS = [
    ("어제 받은 운동화가 작아요. 한 치수 큰 것으로 바꾸고 싶어요.",
     {"category": "교환/반품", "order_id": None, "product": "운동화", "sentiment": "중립",
      "response": "교환 접수 방법을 안내드리겠습니다."}),
    ("주문번호 B5678 블루투스 스피커 결제가 두 번 됐어요. 빨리 환불해 주세요.",
     {"category": "결제/환불", "order_id": "B5678", "product": "블루투스 스피커", "sentiment": "불만",
      "response": "중복 결제를 확인해 환불해 드리겠습니다."}),
    ("이 텀블러는 뚜껑만 따로 살 수 있나요?",
     {"category": "상품 문의", "order_id": None, "product": "텀블러", "sentiment": "중립",
      "response": "뚜껑의 별도 구매 가능 여부를 확인해 안내드리겠습니다."}),
]


def build_messages(query: str, shots=None) -> list[dict]:
    """추론용 messages를 만듦.  shots가 있으면 지시문과 문의 사이에 예시를 넣음 (Few-shot).

    build_messages(q)            ->  system, user                      (Zero-shot, 학습 후 모델)
    build_messages(q, SHOTS)     ->  system, (user, assistant) x 3, user  (Few-shot)
    """
    messages = [{"role": "system", "content": SYSTEM}]
    for q, a in (shots or []):
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": a if isinstance(a, str) else to_json(a)})
    messages.append({"role": "user", "content": query})
    return messages
