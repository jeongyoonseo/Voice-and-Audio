# -*- coding: utf-8 -*-
"""
화자 재구성 단계: Segment 기반 타깃 화자 추출 및 재구성
- SepFormer로 분리된 각 소스를 짧은 segment로 자름
- 각 segment의 화자 임베딩과 타깃 임베딩 간 유사도 계산
- 유사도가 threshold 이상인 segment만 선택하여 타깃 전용 트랙 재구성
"""
import glob
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional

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
SEG_WIN = 1.0                # Segment 윈도우 길이 (초)
SEG_HOP = 0.5                # Segment hop 길이 (초)
VAD_TOP_DB = 35
MIN_SEG_SEC = 0.3            # 최소 segment 길이 (초)
SIMILARITY_THRESHOLD = 0.30  # 유사도 threshold (이 값 이상인 segment만 선택)
WORK_SR = 16000              # 임베딩 추출용 샘플레이트

device = "cuda" if torch.cuda.is_available() else "cpu"
voice_encoder = VoiceEncoder()
spkrec = EncoderClassifier.from_hparams(
    source=ECAPA_MODEL,
    savedir=ECAPA_CACHE,
    run_opts={"device": device},
)


@dataclass
class AudioSegment:
    """오디오 segment와 메타데이터"""
    audio: np.ndarray
    start_time: float      # 원본 파일에서의 시작 시간 (초)
    source_path: str       # 어느 소스 파일에서 왔는지
    sample_rate: int       # 원본 샘플레이트
    similarity: float      # 타깃과의 유사도
    ecapa_sim: float
    resem_sim: float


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
    return voice_encoder.embed_utterance(
        preprocess_wav(audio, source_sr=sr)
    )


def embed_ecapa(audio: np.ndarray, sr: int) -> np.ndarray:
    wav = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
        sr = 16000
    wav = wav.to(device)
    with torch.no_grad():
        emb = spkrec.encode_batch(wav)
    return emb.squeeze().cpu().numpy().astype(np.float32)


def extract_segments(audio: np.ndarray, sr: int) -> List[Tuple[np.ndarray, float]]:
    """
    오디오를 segment로 자름.
    Returns: List of (segment_audio, start_time_in_seconds)
    """
    if len(audio) < int(MIN_SEG_SEC * sr):
        return [(audio, 0.0)]
    
    seg_len = int(SEG_WIN * sr)
    hop = int(SEG_HOP * sr)
    segments = []
    
    for start_idx in range(0, len(audio), hop):
        end_idx = min(start_idx + seg_len, len(audio))
        seg = audio[start_idx:end_idx]
        
        if len(seg) >= int(MIN_SEG_SEC * sr):
            start_time = start_idx / sr
            segments.append((seg, start_time))
    
    return segments if segments else [(audio, 0.0)]


def evaluate_segment(segment: np.ndarray,
                     sr: int,
                     target_ecapa: np.ndarray,
                     target_resem: np.ndarray) -> Tuple[float, float, float]:
    """
    Segment의 타깃 화자 유사도를 계산.
    Returns: (fused_similarity, ecapa_sim, resem_sim)
    """
    # VAD 적용하여 무음 구간 제거
    seg_vad = apply_vad(segment, sr)
    if len(seg_vad) < int(0.2 * sr):  # 너무 짧으면 스킵
        return (0.0, 0.0, 0.0)
    
    # 정규화
    if np.max(np.abs(seg_vad)) > 0:
        seg_vad = seg_vad / (np.max(np.abs(seg_vad)) + 1e-6)
    
    # 16kHz로 리샘플링 (임베딩 추출용)
    seg_16k = resample_np(seg_vad, sr, WORK_SR)
    
    # 임베딩 추출
    try:
        resem_emb = embed_resemblyzer(seg_16k, WORK_SR)
        ecapa_emb = embed_ecapa(seg_16k, WORK_SR)
    except Exception:
        return (0.0, 0.0, 0.0)
    
    # 유사도 계산
    ecapa_sim = safe_cos(target_ecapa, ecapa_emb)
    resem_sim = safe_cos(target_resem, resem_emb)
    
    # 융합 점수
    fused = FUSION_ALPHA * ecapa_sim + (1.0 - FUSION_ALPHA) * resem_sim
    
    return (fused, ecapa_sim, resem_sim)


def process_source_file(source_path: str,
                        target_ecapa: np.ndarray,
                        target_resem: np.ndarray) -> List[AudioSegment]:
    """
    하나의 소스 파일을 segment로 나누고 각 segment의 유사도를 평가.
    Returns: 유사도가 threshold 이상인 segment 리스트
    """
    audio, sr = load_mono(source_path)
    segments_with_time = extract_segments(audio, sr)
    
    selected_segments = []
    
    for seg_audio, start_time in segments_with_time:
        fused_sim, ecapa_sim, resem_sim = evaluate_segment(
            seg_audio, sr, target_ecapa, target_resem
        )
        
        if fused_sim >= SIMILARITY_THRESHOLD:
            selected_segments.append(AudioSegment(
                audio=seg_audio,
                start_time=start_time,
                source_path=source_path,
                sample_rate=sr,
                similarity=fused_sim,
                ecapa_sim=ecapa_sim,
                resem_sim=resem_sim,
            ))
    
    return selected_segments


def reconstruct_target_track_from_segments(all_segments: List[AudioSegment],
                                           source_files: List[str],
                                           output_sr: int,
                                           mixture_path: Optional[str] = None) -> np.ndarray:
    """
    Segment 정보를 사용하여 각 소스 파일에서 타깃 구간을 추출하여 재구성.
    각 segment의 시간 정보를 사용해 원본 소스 파일에서 직접 추출.
    """
    if not all_segments:
        raise ValueError("재구성할 segment가 없습니다.")
    
    # 소스 파일별로 segment 그룹화
    from collections import defaultdict
    segments_by_source = defaultdict(list)
    for seg in all_segments:
        segments_by_source[seg.source_path].append(seg)
    
    # 전체 길이 계산 (가장 긴 소스 파일 기준)
    max_samples = 0
    source_audios_raw = {}
    source_srs_raw = {}
    
    for source_path in source_files:
        if not Path(source_path).exists():
            continue
        audio, sr = load_mono(source_path)
        source_audios_raw[source_path] = audio
        source_srs_raw[source_path] = sr
        audio_16k = resample_np(audio, sr, output_sr)
        max_samples = max(max_samples, len(audio_16k))
    
    if mixture_path and Path(mixture_path).exists():
        mix_audio, mix_sr = load_mono(mixture_path)
        mix_16k = resample_np(mix_audio, mix_sr, output_sr)
        max_samples = max(max_samples, len(mix_16k))
    
    # 각 소스 파일의 시간별 가중치 마스크 생성
    source_weights = {path: np.zeros(max_samples, dtype=np.float32) for path in source_files if Path(path).exists()}
    source_contributions = {path: np.zeros(max_samples, dtype=np.float32) for path in source_files if Path(path).exists()}
    
    for source_path, segs in segments_by_source.items():
        if source_path not in source_audios_raw:
            continue
        
        # 원본 오디오를 16kHz로 리샘플링
        audio_raw = source_audios_raw[source_path]
        sr_raw = source_srs_raw[source_path]
        audio_16k = resample_np(audio_raw, sr_raw, output_sr)
        
        for seg in segs:
            # 16kHz 기준으로 segment 위치 계산 (원본 소스 파일 내의 상대적 시간)
            start_idx_16k = int(seg.start_time * output_sr)
            seg_duration_16k = int(len(seg.audio) * output_sr / seg.sample_rate)
            end_idx_16k = start_idx_16k + seg_duration_16k
            
            if start_idx_16k >= max_samples:
                continue
            if end_idx_16k > max_samples:
                end_idx_16k = max_samples
                seg_duration_16k = end_idx_16k - start_idx_16k
            
            # 원본 소스 파일(이미 16kHz로 변환됨)에서 해당 시간 구간 직접 추출
            if start_idx_16k < len(audio_16k):
                actual_end = min(end_idx_16k, len(audio_16k))
                seg_from_source = audio_16k[start_idx_16k:actual_end].copy()
                
                # 길이가 맞지 않으면 패딩 또는 자르기
                if len(seg_from_source) < seg_duration_16k:
                    padded = np.zeros(seg_duration_16k, dtype=np.float32)
                    padded[:len(seg_from_source)] = seg_from_source
                    seg_from_source = padded
                elif len(seg_from_source) > seg_duration_16k:
                    seg_from_source = seg_from_source[:seg_duration_16k]
            else:
                # 범위 초과 시 segment 자체를 리샘플링하여 사용
                seg_from_source = resample_np(seg.audio, seg.sample_rate, output_sr)
                if len(seg_from_source) > seg_duration_16k:
                    seg_from_source = seg_from_source[:seg_duration_16k]
                elif len(seg_from_source) < seg_duration_16k:
                    padded = np.zeros(seg_duration_16k, dtype=np.float32)
                    padded[:len(seg_from_source)] = seg_from_source
                    seg_from_source = padded
            
            # 유사도 가중치
            weight = seg.similarity ** 1.2
            
            # 해당 구간에 추가
            source_contributions[source_path][start_idx_16k:end_idx_16k] += seg_from_source * weight
            source_weights[source_path][start_idx_16k:end_idx_16k] += weight
    
    # 모든 소스에서 가중 평균으로 합성
    reconstructed = np.zeros(max_samples, dtype=np.float32)
    total_weights = np.zeros(max_samples, dtype=np.float32)
    
    for source_path in source_files:
        if source_path not in source_contributions:
            continue
        
        weights = source_weights[source_path]
        contribution = source_contributions[source_path]
        
        # 가중치가 있는 구간만 사용
        valid_mask = weights > 1e-6
        if np.any(valid_mask):
            # 가중 평균
            contribution[valid_mask] = contribution[valid_mask] / (weights[valid_mask] + 1e-6)
        
        reconstructed += contribution
        total_weights += weights
    
    # 최종 가중 평균 (여러 소스가 겹치는 경우)
    valid = total_weights > 1e-6
    if np.any(valid):
        reconstructed[valid] = reconstructed[valid] / (total_weights[valid] + 1e-6)
    
    # 정규화
    peak = np.max(np.abs(reconstructed))
    if peak > 0.99:
        reconstructed = reconstructed / peak
    
    return reconstructed.astype(np.float32)


def main():
    # SepFormer로 분리된 소스 파일들 찾기
    source_files = sorted(glob.glob("sep_src*.wav"))
    if not source_files:
        print("[ERROR] 분리 결과 파일(sep_src*.wav)이 없습니다.")
        sys.exit(1)
    
    print(f"[INFO] {len(source_files)}개의 소스 파일 발견: {source_files}")
    
    # 타깃 화자 등록 파일 로드 및 임베딩 추출
    if not Path(ENROLL_WAV).exists():
        print(f"[ERROR] 타깃 화자 등록 파일이 없습니다: {ENROLL_WAV}")
        sys.exit(1)
    
    tgt_audio, tgt_sr = load_mono(ENROLL_WAV)
    tgt_audio = apply_vad(tgt_audio, tgt_sr)
    if np.max(np.abs(tgt_audio)) > 0:
        tgt_audio = tgt_audio / (np.max(np.abs(tgt_audio)) + 1e-6)
    
    print("[INFO] 타깃 화자 임베딩 추출 중...")
    tgt_resem = embed_resemblyzer(tgt_audio, tgt_sr)
    tgt_ecapa = embed_ecapa(tgt_audio, tgt_sr)
    print("[OK] 타깃 화자 임베딩 준비 완료")
    
    # 각 소스 파일을 segment로 나누고 타깃 유사도 평가
    all_selected_segments: List[AudioSegment] = []
    
    print(f"\n[INFO] Segment 기반 화자 추출 시작 (threshold={SIMILARITY_THRESHOLD:.2f})")
    print(f"       Segment 설정: 윈도우={SEG_WIN}초, hop={SEG_HOP}초")
    
    for source_path in source_files:
        print(f"\n[처리 중] {source_path}")
        try:
            segments = process_source_file(source_path, tgt_ecapa, tgt_resem)
            all_selected_segments.extend(segments)
            print(f"         -> {len(segments)}개의 타깃 segment 선택됨")
        except Exception as exc:
            print(f"[WARN] {source_path} 처리 실패: {exc}")
            continue
    
    if not all_selected_segments:
        print(f"\n[ERROR] 유사도 threshold({SIMILARITY_THRESHOLD:.2f}) 이상인 segment를 찾지 못했습니다.")
        print("        threshold를 낮추거나 타깃 등록 파일을 확인하세요.")
        sys.exit(1)
    
    print(f"\n[OK] 총 {len(all_selected_segments)}개의 타깃 segment 선택됨")
    
    # Segment 통계 출력
    print("\n[Segment 통계]")
    sims = [seg.similarity for seg in all_selected_segments]
    print(f"  평균 유사도: {np.mean(sims):.3f} (min={np.min(sims):.3f}, max={np.max(sims):.3f})")
    
    # 소스별 segment 개수
    from collections import Counter
    source_counts = Counter(seg.source_path for seg in all_selected_segments)
    print("  소스별 선택된 segment 수:")
    for src, count in source_counts.items():
        print(f"    {src}: {count}개")
    
    # 타깃 트랙 재구성
    print("\n[INFO] 타깃 트랙 재구성 중...")
    try:
        mixture_path = "mixture.wav" if Path("mixture.wav").exists() else None
        reconstructed = reconstruct_target_track_from_segments(
            all_selected_segments, source_files, WORK_SR, mixture_path=mixture_path
        )
        output_duration = len(reconstructed) / WORK_SR
        print(f"[OK] 재구성 완료 (길이: {output_duration:.2f}초)")
    except Exception as exc:
        print(f"[ERROR] 재구성 실패: {exc}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # 결과 저장
    output_path = "target_emphasized.wav"
    sf.write(output_path, reconstructed, WORK_SR)
    print(f"\n[OK] 저장 완료: {output_path}")
    print(f"     선택된 segment 수: {len(all_selected_segments)}")
    print(f"     평균 유사도: {np.mean(sims):.3f}")


if __name__ == "__main__":
    main()