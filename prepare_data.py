import os
import glob

import numpy as np
import librosa
import soundfile as sf

ROOT = "."
OUT_DIR = "data-all"
SEG_SEC = 5.0
N_PER_COUNT = 15
EXTS = (".m4a", ".wav", ".mp3", ".flac", ".aac", ".ogg")

_used_names = set()


def _save(count, idx, y, sr):
    name = f"{count}-{idx}"
    if name in _used_names:
        raise RuntimeError(f"이름 충돌! '{name}' 가 이미 사용됨. 폴더 구성을 확인하세요.")
    _used_names.add(name)
    sf.write(os.path.join(OUT_DIR, name + ".wav"), y.astype(np.float32), sr)


def center_crop(y, sr, seg_sec=SEG_SEC):
    """가운데 seg_sec초만 남기고 앞뒤를 잘라냄. 짧으면 0패딩."""
    n = int(seg_sec * sr)
    if len(y) >= n:
        start = (len(y) - n) // 2
        return y[start:start + n]
    return np.pad(y, (0, n - len(y)))


def even_segments(y, sr, seg_sec=SEG_SEC, n=N_PER_COUNT):
    """긴 신호를 전체에 고르게 펼쳐 n개의 seg_sec초 조각으로 자름(겹치지 않고 사이에 간격)."""
    seglen = int(seg_sec * sr)
    if len(y) < seglen:
        y = np.pad(y, (0, seglen - len(y)))
    if n == 1:
        return [center_crop(y, sr, seg_sec)]
    last_start = len(y) - seglen
    if last_start < seglen * (n - 1):
        print(f"    ! 경고: 파일이 짧아 5초x{n}개를 간격 없이 빠듯하게 자릅니다 "
              f"(길이 {len(y)/sr:.1f}s, 권장 >= {n*seg_sec:.0f}s).")
    starts = [round(i * last_start / (n - 1)) for i in range(n)]
    segs = []
    for s in starts:
        s = min(max(0, s), max(0, len(y) - seglen))
        segs.append(y[s:s + seglen])
    return segs


def audio_files_in(folder):
    fs = [p for p in glob.glob(os.path.join(folder, "*"))
          if os.path.splitext(p)[1].lower() in EXTS]
    return sorted(fs)


def count_subfolders(root):
    """root 바로 아래에서 '정수 이름' 폴더만 골라 (개수, 경로)로 반환."""
    out = []
    for name in sorted(os.listdir(root), key=lambda s: (not s.isdigit(), s)):
        path = os.path.join(root, name)
        if os.path.isdir(path) and name.isdigit():
            out.append((int(name), path))
    return out


def main():
    out_path = os.path.join(ROOT, OUT_DIR)
    os.makedirs(out_path, exist_ok=True)

    subs = count_subfolders(ROOT)
    assert subs, f"{os.path.abspath(ROOT)} 아래에 0,5,... 같은 숫자 폴더가 없습니다."

    for count, folder in subs:
        files = audio_files_in(folder)
        if not files:
            print(f"[{count}] 오디오 없음 -> 건너뜀")
            continue

        if len(files) == 1:
            y, sr = librosa.load(files[0], sr=None, mono=True)
            segs = even_segments(y, sr)
            for j, seg in enumerate(segs, start=1):
                _save(count, j, seg, sr)
            print(f"[{count}] 긴 파일({len(y)/sr:.1f}s) -> 5초x{len(segs)}개 분할")
        else:
            if len(files) != N_PER_COUNT:
                print(f"[{count}] 경고: 파일 {len(files)}개 (기대 {N_PER_COUNT}개). 있는 만큼 처리.")
            for j, f in enumerate(files[:N_PER_COUNT], start=1):
                y, sr = librosa.load(f, sr=None, mono=True)
                _save(count, j, center_crop(y, sr), sr)
            print(f"[{count}] 짧은 클립 {min(len(files), N_PER_COUNT)}개 -> 가운데 5초")

    print(f"\n완료: 총 {len(_used_names)}개 파일을 {out_path}/ 에 저장 (이름 충돌 없음).")


if __name__ == "__main__":
    main()
