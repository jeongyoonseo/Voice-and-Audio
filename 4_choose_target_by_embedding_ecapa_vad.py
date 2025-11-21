# -*- coding: utf-8 -*-
"""
화자 선택 단계: ECAPA + Resemblyzer 융합 임베딩 + VAD/세그먼트 일관성 점수
"""
import glob
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from resemblyzer import VoiceEncoder, preprocess_wav
from speechbrain.pretrained import EncoderClassifier

ENROLL_WAV = "enroll_target_clean.wav"
ECAPA_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
ECAPA_CACHE = "pretrained_spkrec_ecapa"
FUSION_ALPHA = 0.65          # ECAPA 점수 가중치 (나머지는 Resemblyzer)
SEG_WIN = 2.5                # ECAPA 세그먼트 단위(sec)
SEG_HOP = 1.25
VAD_TOP_DB = 35
MIN_SEG_SEC = 1.2

device = "cuda" if torch.cuda.is_available() else "cpu"
voice_encoder = VoiceEncoder()
spkrec = EncoderClassifier.from_hparams(
    source=ECAPA_MODEL,
    savedir=ECAPA_CACHE,
    run_opts={"device": device},
)


@dataclass
class CandidateScore:
    path: str
    duration: float
    fused_score: float
    ecapa_score: float
    resem_score: float
    seg_consistency: float


def load_mono(path: str) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32), sr


def apply_vad(audio: np.ndarray, sr: int) -> np.ndarray:
    intervals = librosa.effects.split(audio, top_db=VAD_TOP_DB)
    if len(intervals) == 0:
        return audio
    return np.concatenate([audio[s:e] for s, e in intervals])


def resample_np(y: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return y.astype(np.float32)
    tensor = torch.from_numpy(y.astype(np.float32)).unsqueeze(0)
    resampled = torchaudio.functional.resample(tensor, sr_from, sr_to)
    return resampled.squeeze(0).numpy().astype(np.float32)


def safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def embed_resemblyzer(audio: np.ndarray, sr: int) -> np.ndarray:
    return voice_encoder.embed_utterance(preprocess_wav(audio, sr))


def embed_ecapa(audio: np.ndarray, sr: int) -> np.ndarray:
    wav = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
        sr = 16000
    wav = wav.to(device)
    with torch.no_grad():
        emb = spkrec.encode_batch(wav)
    return emb.squeeze().cpu().numpy().astype(np.float32)


def gen_segments(audio: np.ndarray, sr: int) -> List[np.ndarray]:
    if len(audio) < int(MIN_SEG_SEC * sr):
        return [audio]
    seg_len = int(SEG_WIN * sr)
    hop = int(SEG_HOP * sr)
    segments = []
    for start in range(0, max(len(audio) - seg_len, 1), hop):
        end = start + seg_len
        if end > len(audio):
            end = len(audio)
        seg = audio[start:end]
        if len(seg) >= int(MIN_SEG_SEC * sr):
            segments.append(seg)
    return segments or [audio]


def evaluate_candidate(path: str,
                       target_ecapa: np.ndarray,
                       target_resem: np.ndarray) -> CandidateScore:
    audio, sr = load_mono(path)
    duration = len(audio) / sr
    audio = apply_vad(audio, sr)
    if np.max(np.abs(audio)) > 0:
        audio = audio / (np.max(np.abs(audio)) + 1e-6)

    resem_emb = embed_resemblyzer(audio, sr)
    ecapa_emb = embed_ecapa(audio, sr)
    ecapa_global = safe_cos(target_ecapa, ecapa_emb)
    resem_score = safe_cos(target_resem, resem_emb)

    seg_audio_16k = resample_np(audio, sr, 16000)
    segs = gen_segments(seg_audio_16k, 16000)
    seg_scores = []
    for seg in segs:
        seg_emb = embed_ecapa(seg, 16000)
        seg_scores.append(safe_cos(target_ecapa, seg_emb))
    seg_consistency = float(np.mean(seg_scores)) if seg_scores else ecapa_global
    ecapa_score = 0.7 * ecapa_global + 0.3 * seg_consistency
    fused = FUSION_ALPHA * ecapa_score + (1.0 - FUSION_ALPHA) * resem_score

    return CandidateScore(
        path=path,
        duration=duration,
        fused_score=fused,
        ecapa_score=ecapa_score,
        resem_score=resem_score,
        seg_consistency=seg_consistency,
    )


def main():
    cands = sorted(
        [p for p in glob.glob("sep_src*.wav")]
        + [p for p in ["tas_src0.wav", "tas_src1.wav"] if Path(p).exists()]
    )
    if not cands:
        print("[ERROR] 분리 결과 파일이 없습니다.")
        sys.exit(1)

    tgt_audio, tgt_sr = load_mono(ENROLL_WAV)
    tgt_audio = apply_vad(tgt_audio, tgt_sr)
    if np.max(np.abs(tgt_audio)) > 0:
        tgt_audio = tgt_audio / (np.max(np.abs(tgt_audio)) + 1e-6)

    tgt_resem = embed_resemblyzer(tgt_audio, tgt_sr)
    tgt_ecapa = embed_ecapa(tgt_audio, tgt_sr)

    scores: List[CandidateScore] = []
    for path in cands:
        try:
            score = evaluate_candidate(path, tgt_ecapa, tgt_resem)
            scores.append(score)
        except Exception as exc:
            print(f"[WARN] {path} 평가 실패: {exc}")

    if not scores:
        print("[ERROR] 화자 후보 점수를 계산하지 못했습니다.")
        sys.exit(1)

    scores.sort(key=lambda x: x.fused_score, reverse=True)
    print("\n[화자 후보 유사도 순위]")
    for idx, item in enumerate(scores, 1):
        print(
            f"{idx:02d}. {item.path:>15s} | score={item.fused_score:.3f} "
            f"(ecapa={item.ecapa_score:.3f}, seg={item.seg_consistency:.3f}, "
            f"res={item.resem_score:.3f}) dur={item.duration:4.1f}s"
        )

    best = scores[0]
    best_wav, best_sr = load_mono(best.path)
    sf.write("target_emphasized.wav", best_wav, best_sr)
    print(f"\n[OK] Selected {best.path} -> target_emphasized.wav (score={best.fused_score:.3f})")


if __name__ == "__main__":
    main()