# -*- coding: utf-8 -*-
"""
SepFormer wsj0-3mix 모델을 1회 실행하여 3개 소스만 추출.
기존 파이프라인과 동일하게 sep_src*.wav (16 kHz)를 생성합니다.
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

try:
    from speechbrain.inference import SepformerSeparation as Separator
except ImportError:
    from speechbrain.pretrained import SepformerSeparation as Separator

MIX_PATH = "mixture.wav"
MODEL_ID = os.environ.get("SEPFORMER_MODEL_ID", "speechbrain/sepformer-wsj03mix")
MODEL_CACHE = os.environ.get("SEPFORMER_MODEL_DIR", "pretrained_sepformer_3mix")
WORK_SR = 8000                      # 모델 학습 SR
OUTPUT_SR = 16000                   # 파이프라인 표준
NUM_SOURCES = 3
MIN_SRC_RMS = 1.5e-4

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
    if wave_np.ndim != 1:
        raise ValueError(f"Expected mono waveform, got shape {wave_np.shape}")
    mix_tensor = torch.from_numpy(wave_np).unsqueeze(0).float()
    with torch.no_grad():
        est = separator.separate_batch(mix_tensor)
    est = est.squeeze(0).cpu().numpy()  # [T, num_spk]
    return est.T.astype(np.float32)


def save_source(src_8k: np.ndarray, idx: int) -> str:
    src_16k = resample_np(src_8k, WORK_SR, OUTPUT_SR)
    out_path = f"sep_src{idx}.wav"
    sf.write(out_path, src_16k, OUTPUT_SR)
    return out_path


def main():
    if not Path(MIX_PATH).exists():
        raise FileNotFoundError(MIX_PATH)

    mix, sr = load_mono(MIX_PATH)
    mix_8k = resample_np(mix, sr, WORK_SR)
    if rms(mix_8k) < 1e-7:
        raise RuntimeError("입력 신호 에너지가 너무 낮습니다.")

    print(f"[INFO] Loading SepFormer model ({MODEL_ID}) on {DEVICE} ...")
    separator = Separator.from_hparams(
        source=MODEL_ID,
        savedir=MODEL_CACHE,
        run_opts={"device": DEVICE},
    )

    est_sources = separate_once(mix_8k, separator)
    saved_paths: List[str] = []
    for idx, src in enumerate(est_sources[:NUM_SOURCES]):
        if rms(src) < MIN_SRC_RMS:
            continue
        saved_paths.append(save_source(src, idx))

    if not saved_paths:
        raise RuntimeError("분리 결과가 비어 있습니다. 입력을 확인하세요.")

    print(f"[OK] Saved {len(saved_paths)} sources (sr={OUTPUT_SR}): {saved_paths}")


if __name__ == "__main__":
    main()