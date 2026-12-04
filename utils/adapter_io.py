"""Adapter 준비 (실습 080 · 090).

기본 : 실습 070이 저장한 out/qlora-qwen25를 사용 (Colab은 Google Drive, Kaggle은 노트북에서 찾은 /kaggle/input 경로를 넘겨받음)
use_instructor=True : 강사가 GitHub Release에 올린 Adapter(qlora-qwen25.zip)를 내려받아 사용
"""
import os
import urllib.request
import zipfile

INSTRUCTOR_ADAPTER_URL = (
    "https://github.com/ironmanciti/small-llm-finetuning-lab/releases/download/adapter/qlora-qwen25.zip")


def prepare_adapter(path: str = "out/qlora-qwen25", use_instructor: bool = False,
                    url: str = INSTRUCTOR_ADAPTER_URL) -> str:
    if use_instructor:
        path = "out/qlora-qwen25-instructor"
        if not os.path.exists(os.path.join(path, "adapter_config.json")):
            os.makedirs(path, exist_ok=True)
            zip_path = path + ".zip"
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(path)
    if not os.path.exists(os.path.join(path, "adapter_config.json")):
        raise FileNotFoundError(
            f"{path}에 Adapter가 없음.  실습 070을 먼저 실행하거나 USE_INSTRUCTOR = True로 바꿈.  "
            "Kaggle은 실습 070 노트북을 Save Version 한 뒤, 오른쪽 패널 Input → Add Input으로 추가")
    print("Adapter :", path, sorted(os.listdir(path)))
    return path
