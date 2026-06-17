import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

for fp in [r"C:\Windows\Fonts\malgun.ttf",
           "/Library/Fonts/AppleGothic.ttf",
           "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"]:
    if os.path.exists(fp):
        fm.fontManager.addfont(fp)
        plt.rcParams['font.family'] = fm.FontProperties(fname=fp).get_name()
        break
plt.rcParams['axes.unicode_minus'] = False

CLIP = "30-1"

# (라벨, 폴더, 1D 여부)
SOURCES = [
    ("파형",      "waveforms",           True),
    ("STFT",     "mfcc-diagram",         False),
    ("멜",        "mel-spectrograms",     False),
    ("CQT",       "cqt-spectrograms",     False),
    ("웨이블릿",  "wavelet-scalograms",   False),
]

fig, axes = plt.subplots(5, 1, figsize=(10, 11))

for ax, (label, folder, is_1d) in zip(axes, SOURCES):
    path = os.path.join(folder, CLIP + ".npy")
    if not os.path.exists(path):
        ax.text(0.5, 0.5, f"파일 없음: {path}", ha="center", va="center",
                transform=ax.transAxes, color="red")
        ax.set_title(label); ax.set_xticks([]); ax.set_yticks([])
        continue
    x = np.load(path)
    if is_1d:
        ax.plot(x, lw=0.4, color="steelblue")
        ax.set_xlim(0, len(x)); ax.set_yticks([])
        ax.set_xlabel("샘플")
    else:
        ax.imshow(x, aspect="auto", origin="lower", cmap="magma")
        ax.set_xlabel("시간 프레임"); ax.set_ylabel("주파수 빈")
    ax.set_title(label)

plt.tight_layout()
plt.savefig("five_transforms.png", dpi=150, bbox_inches="tight")
print("저장 완료: five_transforms.png")
