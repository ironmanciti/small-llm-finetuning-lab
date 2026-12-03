"""그래프의 한글 글꼴 설정 (Colab · Kaggle).

한 번 실행 :  !apt-get -qq install -y fonts-nanum > /dev/null
그 뒤 set_korean_font()를 호출.
"""
import os

import matplotlib.pyplot as plt
from matplotlib import font_manager

NANUM = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"


def set_korean_font():
    if os.path.exists(NANUM):
        font_manager.fontManager.addfont(NANUM)
        plt.rcParams["font.family"] = "NanumGothic"
    plt.rcParams["axes.unicode_minus"] = False
