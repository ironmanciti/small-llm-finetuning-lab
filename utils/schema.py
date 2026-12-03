"""출력 JSON의 스키마 검증.

validate(text) -> (ok, obj, reason)
    ok     : 검증 통과 여부
    obj    : json.loads()로 변환한 dict (변환 실패이면 None)
    reason : 실패 이유 ("" 이면 통과)

JSON 외의 텍스트가 섞이면 변환 실패로 처리함 (스키마 위반).
"""
import json

from .prompt import CATEGORIES, SENTIMENTS, FIELDS


def validate(text: str):
    if not isinstance(text, str):
        return False, None, "parse_error"
    try:
        obj = json.loads(text.strip())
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

    if obj["category"] not in CATEGORIES:
        return False, obj, "invalid_value:category"
    if obj["sentiment"] not in SENTIMENTS:
        return False, obj, "invalid_value:sentiment"
    for f in ("order_id", "product"):
        if obj[f] is not None and not isinstance(obj[f], str):
            return False, obj, f"invalid_type:{f}"
    if not isinstance(obj["response"], str) or not obj["response"].strip():
        return False, obj, "invalid_type:response"
    return True, obj, ""
