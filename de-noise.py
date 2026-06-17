import os
import glob

import numpy as np
import librosa
import soundfile as sf
from scipy.signal import stft, istft

from acoustic_common import RAW_DIR, CLEAN_DIR, SR

NPERSEG = 1024
OVERSUB = 1.5
FLOOR = 0.02


def noise_profile(noise_files):
    profs = []
    for f in noise_files:
        y, _ = librosa.load(f, sr=SR, mono=True)
        _, _, Z = stft(y, fs=SR, nperseg=NPERSEG)
        profs.append(np.mean(np.abs(Z), axis=1, keepdims=True))
    return np.mean(profs, axis=0)


def denoise(y, prof):
    _, _, Z = stft(y, fs=SR, nperseg=NPERSEG)
    mag, ph = np.abs(Z), np.angle(Z)
    clean = np.maximum(mag - OVERSUB * prof, FLOOR * mag)
    _, out = istft(clean * np.exp(1j * ph), fs=SR)
    return out.astype(np.float32)


def main():
    os.makedirs(CLEAN_DIR, exist_ok=True)
    noise_files = sorted(glob.glob(os.path.join(RAW_DIR, "0-*")))
    assert noise_files, "0-* (빈 상자) 노이즈 파일이 없습니다."
    prof = noise_profile(noise_files)
    print(f"노이즈 파일 {len(noise_files)}개로 평균 스펙트럼 계산 완료")

    for f in sorted(glob.glob(os.path.join(RAW_DIR, "*"))):
        name = os.path.splitext(os.path.basename(f))[0]
        if '-' not in name:
            continue
        y, _ = librosa.load(f, sr=SR, mono=True)
        out = denoise(y, prof)
        sf.write(os.path.join(CLEAN_DIR, name + ".wav"), out, SR)
        print("clean:", name)


if __name__ == "__main__":
    main()