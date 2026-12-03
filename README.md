# LLM의 작동 원리와 오픈 웨이트 모델 파인튜닝 — 실습 노트북

실습은 Google Colab에서 실행합니다.  Colab에서 GPU가 배정되지 않으면 Kaggle(GPU T4 x2)에서 같은 노트북을 실행합니다.
첫 셀이 실행 환경(Colab · Kaggle)을 자동으로 구분합니다.

## 준비

1. GitHub의 노트북을 Colab에서 엶
   `https://colab.research.google.com/github/ironmanciti/llm-finetuning-lab/blob/main/template_010_make_dataset.ipynb`
   (노트북 파일 이름만 바꿔서 사용)
2. GPU가 필요한 노트북은 런타임 → 런타임 유형 변경 → GPU 선택
3. 첫 셀을 실행하면 저장소를 `/content/llm-finetuning-lab`(Kaggle은 `/kaggle/working/llm-finetuning-lab`)에 내려받고 라이브러리(`requirements.txt`)를 설치

### Kaggle에서 실행할 때

1. Kaggle에서 Create → New Notebook → File → Import Notebook으로 GitHub의 노트북을 불러옴
2. 위쪽 메뉴 Settings → Accelerator → GPU T4 x2, 인터넷 켜기 (전화번호 인증 필요)
3. 첫 셀이 GPU 한 장만 사용하도록 설정 (Colab의 T4와 같은 조건).  인터넷이 꺼져 있으면 안내 메시지를 출력하고 멈춤

## 결과 저장

- 실습 010에서 각자 학습 데이터를 만들어 `out/data`에 저장 (seed 42 고정 : 누가 실행해도 같은 데이터)
  - 이후 실습은 `utils/data.py`의 `data_file()`로 `out/data`의 파일을 읽음.  없으면 저장소의 `data/`를 사용 (Kaggle 포함)
- 실습 000 · 010 · 050 · 060 · 080 · 100 · 110은 첫 셀에서 `out/`을 저장 위치에 연결
  - Colab : Google Drive의 `내 드라이브/llm-finetuning-out`
  - Kaggle : `/kaggle/working/out`.  세션이 끝나면 지워지므로 Save Version으로 노트북 출력에 보존
- 실습 080의 Adapter(`out/qlora-qwen3`)가 Drive에 남아 실습 100 · 110에서 그대로 사용됨
- Kaggle은 실습 080을 Save Version 한 뒤, 실습 100 · 110 노트북의 Input → Add Input에서 실습 080 노트북을 추가.  `/kaggle/input` 아래의 `qlora-qwen3` 폴더를 자동으로 찾음
- 학습이 지연되거나 실패하면 실습 100 · 110의 「Adapter 준비」 셀에서 `USE_INSTRUCTOR = True`로 강사가 제공한 Adapter를 내려받음

강사 준비 : 실습 080을 GPU에서 실행해 만든 `out/qlora-qwen3` 폴더를 `qlora-qwen3.zip`으로 묶어 GitHub 저장소의 Release(태그 `adapter`)에 첨부.
주소는 `utils/adapter_io.py`의 `INSTRUCTOR_ADAPTER_URL`

## 노트북 구성

- 완성본 `000_…ipynb` ~ `110_…ipynb` : 교재.  모든 코드가 실행되는 상태이며, 코드 줄마다 하는 일을 주석으로 설명
- `template_000_…ipynb` ~ `template_110_…ipynb` : 수강생용.  완성본에서 markdown, 주석 줄, def · class 줄만 남김.  강사 설명을 들으며 주석 아래에 코드를 작성
- 환경 준비, GPU 설정, 예제 데이터 셀(`keep` 태그)은 template에서도 그대로 둠
- `Template_Creation.ipynb` : 완성본을 고친 뒤 실행하면 template_ 노트북을 다시 만듦

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `0xx_…ipynb`, `1xx_…ipynb` | 완성본 노트북 13개 |
| `template_…ipynb` | 수강생용 노트북 13개 |
| `Template_Creation.ipynb` | template_ 노트북 생성기 |
| `data/` | train 1,585건 · validation 100건 · test 100건 (합성 데이터), raw.jsonl.  실습 010의 결과와 같은 파일 (out/data가 없을 때 사용) |
| `utils/` | 제공 코드 : prompt, schema, data, generate, metrics, quant, decoder_block, reasoning, infer, adapter_io, plot |
| `tools/make_dataset.py` | 데이터 생성 · 정규화 · 중복 제거 · 분할 (실습 010에서 실행, seed 42) |
| `requirements.txt` | 라이브러리 버전 고정 |
| `out/` | 실행하면 생성됨 (Colab은 Google Drive의 `llm-finetuning-out`, Kaggle은 `/kaggle/working/out`) : Adapter, 평가 응답, 결과표 |

## 실습 순서와 의존 관계

| 노트북 | GPU | 시간 | 이전 실습에서 사용하는 것 |
|---|---|---|---|
| 000_environment_check | 필요 | 10분 | |
| 010_make_dataset | 불필요 | 30분 | → `out/data` 생성 (050 · 060 · 080 · 100에서 사용) |
| 015_tokenizer_embedding | 불필요 | 30분 | |
| 020_decoder_block | 불필요 | 30분 | |
| 030_qwen_architecture | 권장 | 85분 | |
| 040_generation | 필요 | 45분 | |
| 050_instruction_data | 불필요 | 30분 | |
| 060_lora_qwen25 | 필요 | 90분 | chat() (utils/generate.py) |
| 070_quantization | 필요 | 45분 | |
| 080_qlora_qwen3 | 필요 | 150분 | → `out/qlora-qwen3` 생성 (Colab은 Drive, Kaggle은 노트북 출력) |
| 090_reasoning_compare | 필요 | 15분 | |
| 100_evaluation | 필요 | 75분 | `out/qlora-qwen3` (실습 080) |
| 110_adapter_save_reload | 필요 | 15분 | `out/qlora-qwen3`, `after_outputs.json` (실습 080) |

## 강의 전에 실제 GPU에서 확인할 것

1. 실습 060 · 080의 GPU별 설정(BATCH, MAX_LEN, MAX_STEPS)은 시작값.  T4 · L4에서 시간을 재고 노트북의 `CFG` 셀에 기록
2. 실습 100 : 세 조건 300건 생성 시간 (`BATCH_SIZE = 8`로 묶어서 생성)
3. 실습 110 : 다시 불러온 모델의 Greedy 응답이 실습 080의 저장 응답과 같은지
4. 실습 070 · 090의 확인 문구는 예상 결과.  실행 후 문구 확정
"# small-llm-finetuning-lab" 
