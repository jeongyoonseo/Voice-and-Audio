# -*- coding: utf-8 -*-
"""
Libri4Mix 기반 SepFormer(BSS) 다화자 분리 스크립트.
- 4명 분리 모델을 사용하되 잔차 반복(peeled residual)을 통해 최대 5명까지 후보 생성
- 출력은 기존 sep_src*.wav 규칙을 유지하며 16 kHz로 저장
"""
import os
os.environ["SPEECHBRAIN_LOCAL_CACHE_STRATEGY"] = "copy"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import soundfile as sf
import torch
import torchaudio
from pathlib import Path
from typing import List
#from speechbrain.inference import SepformerSeparation as Separator
try:
    # SpeechBrain 1.x 스타일
    from speechbrain.inference import SepformerSeparation as Separator
except ImportError:
    # SpeechBrain 0.5.x 스타일 (지금 우리가 쓰는 버전)
    from speechbrain.pretrained import SepformerSeparation as Separator

MIX_PATH = "mixture.wav"
MODEL_ID = os.environ.get("LIBRIMIX_MODEL_ID", "hahmadraz/sepformer-libri4mix")
MODEL_CACHE = os.environ.get("LIBRIMIX_MODEL_DIR", "pretrained_sepformer_librimix4")
WORK_SR = 48000                     # 모델 학습 SR
OUTPUT_SR = 16000                   # 나머지 파이프라인과 동일하게 유지
MAX_ITERS = 1                       # 1회는 기본, 필요 시 잔차 2회까지
MAX_SOURCES = 5                     # sep_src 후보 최대 개수
MIN_SRC_RMS = 1.5e-4                # 소스 유효성 임계값
STOP_RMS_RATIO = 0.045              # 잔차/초기 RMS 비율이 이보다 작으면 종료

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32)
    return float(np.sqrt(np.mean(np.square(x)))) + 1e-12


def resample_np(y: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return y.astype(np.float32)
    tensor = torch.from_numpy(y.astype(np.float32)).unsqueeze(0)
    resampled = torchaudio.functional.resample(tensor, sr_from, sr_to)
    return resampled.squeeze(0).numpy().astype(np.float32)


def load_mono(path: str) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32), sr


def separate_once(wave_np: np.ndarray, separator: Separator) -> np.ndarray:
    """단일 반복에서 분리 결과(np.ndarray [num_spk, T]) 반환."""
    if wave_np.ndim != 1:
        raise ValueError(f"Expected mono waveform, got shape {wave_np.shape}")
    mix_tensor = torch.from_numpy(wave_np).unsqueeze(0).float()
    with torch.no_grad():
        est = separator.separate_batch(mix_tensor)
    est = est.squeeze(0).cpu().numpy()        # [T, num_spk]
    return est.T.astype(np.float32)           # -> [num_spk, T]


def save_source(src_48k: np.ndarray, idx: int) -> str:
    src_16k = resample_np(src_48k, WORK_SR, OUTPUT_SR)
    out_path = f"sep_src{idx}.wav"
    sf.write(out_path, src_16k, OUTPUT_SR)
    return out_path


def main():
    if not Path(MIX_PATH).exists():
        raise FileNotFoundError(MIX_PATH)

    mix_16k, mix_sr = load_mono(MIX_PATH)
    mix_48k = resample_np(mix_16k, mix_sr, WORK_SR)
    baseline_rms = rms(mix_48k)
    if baseline_rms < 1e-7:
        raise RuntimeError("입력 신호 에너지가 너무 낮습니다.")

    separator = Separator.from_hparams(
        source=MODEL_ID,
        savedir=MODEL_CACHE,
        run_opts={"device": DEVICE},
    )

    cur = mix_48k.copy()
    saved_paths: List[str] = []
    out_idx = 0

    for it in range(MAX_ITERS):
        if rms(cur) < MIN_SRC_RMS or out_idx >= MAX_SOURCES:
            break

        est_sources = separate_once(cur, separator)
        if est_sources.size == 0:
            break

        used = np.zeros_like(cur)
        for src in est_sources:
            if out_idx >= MAX_SOURCES:
                break
            if rms(src) < MIN_SRC_RMS:
                continue
            saved_paths.append(save_source(src, out_idx))
            used += src[: len(used)]
            out_idx += 1

        if not saved_paths:
            # 첫 반복에서도 저장된 소스가 없다면 중단
            break
        if out_idx >= MAX_SOURCES:
            break

        residual = cur - used
        resid_ratio = rms(residual) / baseline_rms
        if resid_ratio < STOP_RMS_RATIO:
            break
        cur = residual

    if not saved_paths:
        raise RuntimeError("분리된 소스를 저장하지 못했습니다. 입력을 확인하세요.")

    print(f"[OK] Saved {len(saved_paths)} candidate sources (sr={OUTPUT_SR}): {saved_paths}")


if __name__ == "__main__":
    main()