import numpy as np, soundfile as sf, librosa

def ratio_mask_refine(mix, tgt, sr=16000, n_fft=1024, hop=256, floor=1e-3, p=1.2, min_energy_ratio=0.01):
    """
    Ratio mask 기반 타깃 강조 정제.
    Args:
        min_energy_ratio: 타깃 에너지가 mixture 대비 이 값보다 작으면 mixture로 fallback
    """
    # 타깃이 비어있거나 너무 작은 구간 감지 및 보완
    mix_energy = np.abs(mix)
    tgt_energy = np.abs(tgt)
    
    # 짧은 구간에서의 에너지 비교 (0.5초 윈도우)
    window_samples = int(0.5 * sr)
    mix_energy_smooth = np.convolve(mix_energy, np.ones(window_samples)/window_samples, mode='same')
    tgt_energy_smooth = np.convolve(tgt_energy, np.ones(window_samples)/window_samples, mode='same')
    
    # 타깃이 너무 작은 구간은 mixture로 대체
    energy_ratio = tgt_energy_smooth / (mix_energy_smooth + 1e-8)
    mask_low = energy_ratio < min_energy_ratio
    
    # 보완된 타깃 신호 (낮은 에너지 구간은 mixture 사용)
    tgt_enhanced = tgt.copy()
    tgt_enhanced[mask_low] = mix[mask_low] * 0.3  # mixture에서 약하게 가져옴
    
    # 타깃과 mixture 길이 맞추기
    min_len = min(len(mix), len(tgt_enhanced))
    mix = mix[:min_len]
    tgt_enhanced = tgt_enhanced[:min_len]
    
    X = librosa.stft(mix, n_fft=n_fft, hop_length=hop, window='hann')
    T = librosa.stft(tgt_enhanced, n_fft=n_fft, hop_length=hop, window='hann')
    magX, phaX = np.abs(X), np.angle(X)
    magT = np.abs(T)
    magR = np.maximum(magX - magT, 0.0)
    M = (magT**p) / (magT**p + np.maximum(magR, floor)**p + 1e-8)
    Y = M * X
    y = librosa.istft(Y, hop_length=hop, window='hann', length=len(mix))
    pk = np.max(np.abs(y))
    if pk > 1: y = y / pk
    return y

if __name__ == "__main__":
    mix, sr = sf.read("mixture.wav")
    tgt, sr2 = sf.read("target_emphasized.wav")
    if sr2 != sr:
        raise RuntimeError("SR mismatch; make sure both are same SR")
    
    # 타깃 길이 확인 및 보완
    if len(tgt) < len(mix):
        # 타깃이 짧으면 뒤에 0 패딩
        tgt_padded = np.zeros_like(mix)
        tgt_padded[:len(tgt)] = tgt
        tgt = tgt_padded
    elif len(tgt) > len(mix):
        # 타깃이 길면 잘라냄
        tgt = tgt[:len(mix)]
    
    y = ratio_mask_refine(mix, tgt, sr=sr)
    sf.write("target_emphasized_maskref.wav", y, sr)
    print("Saved target_emphasized_maskref.wav")