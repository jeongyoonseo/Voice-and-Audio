# -*- coding: utf-8 -*-
"""
SepFormer 분리 품질 진단 스크립트
--------------------------------
- Libri4Mix 기반 SepFormer로 다화자 분리를 수행하고 각 소스의 RMS/길이/유사도 등을 리포트합니다.
- 반복 잔차 분리 과정을 시각화해 화자 혼입 여부를 빠르게 점검할 수 있습니다.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from resemblyzer import VoiceEncoder, preprocess_wav
# from speechbrain.inference import SepformerSeparation as Separator
# from speechbrain.pretrained import EncoderClassifier
try:
    # SpeechBrain 1.x 스타일
    from speechbrain.inference import SepformerSeparation as Separator
except ImportError:
    # SpeechBrain 0.5.x 스타일 (지금 우리가 쓰는 버전)
    from speechbrain.pretrained import SepformerSeparation as Separator
    from speechbrain.pretrained import EncoderClassifier
os.environ["SPEECHBRAIN_LOCAL_CACHE_STRATEGY"] = "copy"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

DEFAULT_MODEL = "hahmadraz/sepformer-libri4mix"
DEFAULT_SAVEDIR = "pretrained_sepformer_librimix4"
WORK_SR = 48000
OUT_SR = 16000
MIN_SRC_RMS = 1.5e-4


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32)
    return float(np.sqrt(np.mean(np.square(x)))) + 1e-12


def load_mono(path: str) -> tuple[np.ndarray, int]:
    y, sr = sf.read(path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y.astype(np.float32), sr


def resample_np(y: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return y.astype(np.float32)
    tensor = torch.from_numpy(y.astype(np.float32)).unsqueeze(0)
    resampled = torchaudio.functional.resample(tensor, sr_from, sr_to)
    return resampled.squeeze(0).numpy().astype(np.float32)


def separate_once(wave_np: np.ndarray, separator: Separator) -> np.ndarray:
    mix_tensor = torch.from_numpy(wave_np).unsqueeze(0).float()
    with torch.no_grad():
        est = separator.separate_batch(mix_tensor)
    return est.squeeze(0).cpu().numpy().T.astype(np.float32)


def apply_vad(audio: np.ndarray, sr: int) -> np.ndarray:
    intervals = librosa.effects.split(audio, top_db=35)
    if len(intervals) == 0:
        return audio
    return np.concatenate([audio[s:e] for s, e in intervals])


class EmbeddingHelper:
    """ECAPA + Resemblyzer 임베딩을 한 번에 제공."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.voice_encoder = VoiceEncoder()
        self.ecapa = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_spkrec_ecapa",
            run_opts={"device": device},
        )

    def embed(self, audio: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
        audio = audio.astype(np.float32)
        res = {}
        res["resemblyzer"] = self.voice_encoder.embed_utterance(
            preprocess_wav(audio, sr)
        )
        wav = torch.from_numpy(audio).unsqueeze(0)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        wav = wav.to(self.device)
        with torch.no_grad():
            emb = self.ecapa.encode_batch(wav)
        res["ecapa"] = emb.squeeze().cpu().numpy().astype(np.float32)
        return res

    @staticmethod
    def cos(a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)


def diagnose(args: argparse.Namespace):
    mix, sr = load_mono(args.mixture)
    mix_work = resample_np(mix, sr, WORK_SR)
    baseline_rms = rms(mix_work)
    device = "cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu"

    separator = Separator.from_hparams(
        source=args.model_id,
        savedir=args.savedir,
        run_opts={"device": device},
    )

    tgt_embeds: Optional[Dict[str, np.ndarray]] = None
    embedder: Optional[EmbeddingHelper] = None
    if args.enroll and Path(args.enroll).exists():
        enroll, sr_e = load_mono(args.enroll)
        enroll = apply_vad(enroll, sr_e)
        embedder = EmbeddingHelper(device)
        tgt_embeds = embedder.embed(enroll, sr_e)
        print(f"[INFO] Target embedding 준비 완료 ({args.enroll})")
    elif args.enroll:
        print(f"[WARN] 등록 파일 {args.enroll} 이 없어 임베딩 비교를 건너뜁니다.")

    cur = mix_work.copy()
    diagnostics: List[Dict] = []
    saved_paths: List[str] = []

    for it in range(args.max_iters):
        if rms(cur) < MIN_SRC_RMS or len(saved_paths) >= args.max_sources:
            break
        est_sources = separate_once(cur, separator)
        if est_sources.size == 0:
            break

        combined = np.zeros_like(cur)
        for local_idx, src in enumerate(est_sources):
            if len(saved_paths) >= args.max_sources:
                break
            src_rms = rms(src)
            if src_rms < MIN_SRC_RMS:
                continue

            src16 = resample_np(src, WORK_SR, OUT_SR)
            out_path = None
            if args.dump_wavs:
                out_path = f"diag_src{len(saved_paths)}.wav"
                sf.write(out_path, src16, OUT_SR)
                saved_paths.append(out_path)

            entry: Dict = {
                "idx": len(saved_paths),
                "iter": it,
                "local_idx": local_idx,
                "dur_sec": len(src) / WORK_SR,
                "rms": src_rms,
                "rms_rel_db": 20.0 * np.log10(src_rms / baseline_rms + 1e-12),
                "path": out_path,
            }

            if tgt_embeds and embedder:
                emb_src = embedder.embed(src16, OUT_SR)
                entry["sim_resemblyzer"] = embedder.cos(
                    tgt_embeds["resemblyzer"], emb_src["resemblyzer"]
                )
                entry["sim_ecapa"] = embedder.cos(
                    tgt_embeds["ecapa"], emb_src["ecapa"]
                )

            diagnostics.append(entry)
            combined[: len(src)] += src

        cur = cur - combined

    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(diagnostics, f, ensure_ascii=False, indent=2)
        print(f"[OK] 리포트 저장: {args.report}")

    if diagnostics:
        print("\n[진단 요약]")
        for d in diagnostics:
            msg = (
                f"#{d['idx']:02d} (iter {d['iter']}, local {d['local_idx']}) "
                f"dur={d['dur_sec']:.2f}s rms_rel={d['rms_rel_db']:.1f} dB"
            )
            if "sim_ecapa" in d:
                msg += (
                    f" | sim(ecapa)={d['sim_ecapa']:.3f}, "
                    f"sim(resem)={d['sim_resemblyzer']:.3f}"
                )
            if d["path"]:
                msg += f" -> {d['path']}"
            print(msg)
    else:
        print("[WARN] 유효한 소스를 추출하지 못했습니다.")


def parse_args():
    ap = argparse.ArgumentParser(description="SepFormer 다화자 분리 진단")
    ap.add_argument("--mixture", default="mixture.wav")
    ap.add_argument("--enroll", default="enroll_target_clean.wav")
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--savedir", default=DEFAULT_SAVEDIR)
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--max-sources", type=int, default=5)
    ap.add_argument("--dump-wavs", action="store_true", help="diag_src*.wav 저장")
    ap.add_argument(
        "--report",
        default="diag_sepformer_report.json",
        help="JSON 리포트 경로 (빈 문자열이면 저장 안 함)",
    )
    ap.add_argument("--force-cpu", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    diagnose(parse_args())

