# Target Speaker Extraction Prototype

## Quickstart (Windows)
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_all.py
```

## 업데이트 요약

### 화자 분리 및 재구성 파이프라인

1. **`2_sepformer_iterative.py`**: SpeechBrain `sepformer-wsj03mix`를 한 번만 실행해 3개의 `sep_src*.wav`를 생성합니다 (8 kHz → 16 kHz 리샘플 포함).

2. **`4_choose_target_by_embedding_ecapa_vad.py`**: **Segment 기반 타깃 화자 재구성** 방식
   - 각 `sep_src*.wav` 파일을 1초 윈도우, 0.5초 hop으로 segment로 분할
   - 각 segment에 대해 ECAPA + Resemblyzer 융합 임베딩 추출
   - 타깃 화자 임베딩과의 코사인 유사도 계산
   - 유사도가 threshold(기본 0.30) 이상인 segment만 선택
   - 선택된 segment들을 시간 순서대로 재배치하여 `target_emphasized.wav` 생성
   - 겹치는 구간은 유사도 기반 가중 평균으로 처리

3. **`2b_sepformer_diag.py`**: (선택) 다화자 분리 품질을 진단하는 스크립트로 JSON 리포트(`diag_sepformer_report.json`)와 `diag_src*.wav`를 생성합니다.

### Segment 기반 재구성의 장점
- 타깃 화자만 포함된 segment만 선택하여 다른 화자 혼입 최소화
- 시간 단위로 세밀한 화자 식별 가능
- 여러 소스 파일에서 타깃 화자 segment를 모아 재구성 가능

## 진단 스크립트 사용 예시
```powershell
cd fourth\target-speaker-extraction-proto
python 2b_sepformer_diag.py --dump-wavs
# 또는 특정 파일을 지정
python 2b_sepformer_diag.py --mixture some_mix.wav --enroll target.wav --report custom_report.json
```

