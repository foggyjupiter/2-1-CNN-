import os
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy.optimize import curve_fit

for fp in [r"C:\Windows\Fonts\malgun.ttf",
           "/Library/Fonts/AppleGothic.ttf",
           "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"]:
    if os.path.exists(fp):
        fm.fontManager.addfont(fp)
        plt.rcParams['font.family'] = fm.FontProperties(fname=fp).get_name()
        break
plt.rcParams['axes.unicode_minus'] = False

DATA_DIR = "data-all"
COUNTS = list(range(0, 101, 5))
N_PER_COUNT = 15
SR = 22050

rms_data = {c: [] for c in COUNTS}
for c in COUNTS:
    for j in range(1, N_PER_COUNT + 1):
        path = os.path.join(DATA_DIR, f"{c}-{j}.wav")
        if not os.path.exists(path):
            print(f"파일 없음: {path}")
            continue
        y, _ = librosa.load(path, sr=SR, mono=True)
        rms = np.sqrt(np.mean(y ** 2))
        rms_data[c].append(rms)

counts_arr = np.array([c for c in COUNTS if len(rms_data[c]) > 0])
means = np.array([np.mean(rms_data[c]) for c in counts_arr])
stds  = np.array([np.std(rms_data[c])  for c in counts_arr])

# CSV로 요약 저장
with open("energy_summary.csv", "w", encoding="utf-8") as f:
    f.write("count,mean_rms,std_rms,n_samples\n")
    for c, m, s in zip(counts_arr, means, stds):
        f.write(f"{c},{m:.6f},{s:.6f},{len(rms_data[c])}\n")
print("CSV 저장: energy_summary.csv")

# 피팅
# 0개 클래스(잡음만)는 피팅 기준점에서 제외할 수도 있음. 일단 전부 사용.
def f_linear(N, a, b):       return a * N + b
def f_sqrt(N, a, b):         return a * np.sqrt(N) + b
def f_log(N, a, b):          return a * np.log1p(N) + b
def f_power(N, a, k, b):     return a * np.power(N, k) + b

fits = {}
# 선형
popt, _ = curve_fit(f_linear, counts_arr, means)
fits["linear"] = (f_linear, popt, f"$E = {popt[0]:.4g}\\,N + {popt[1]:.4g}$")
# 제곱근
popt, _ = curve_fit(f_sqrt, counts_arr, means)
fits["sqrt"] = (f_sqrt, popt, f"$E = {popt[0]:.4g}\\,\\sqrt{{N}} + {popt[1]:.4g}$")
# 로그
popt, _ = curve_fit(f_log, counts_arr, means)
fits["log"] = (f_log, popt, f"$E = {popt[0]:.4g}\\,\\log(1+N) + {popt[1]:.4g}$")
try:
    popt, _ = curve_fit(f_power, counts_arr, means, p0=[0.001, 0.5, 0.0],
                         maxfev=5000)
    fits["power"] = (f_power, popt, f"$E = {popt[0]:.4g}\\,N^{{{popt[1]:.3f}}} + {popt[2]:.4g}$")
except Exception as e:
    print(f"power 피팅 실패: {e}")

# R^2 게산
print("\n--- 피팅 결과 ---")
ss_tot = np.sum((means - np.mean(means)) ** 2)
for name, (func, popt, label) in fits.items():
    pred = func(counts_arr, *popt)
    ss_res = np.sum((means - pred) ** 2)
    r2 = 1 - ss_res / ss_tot
    print(f"{name:8s}  R² = {r2:.5f}   {label}")
    fits[name] = (func, popt, label, r2)

# 시각화
fig, ax = plt.subplots(figsize=(10, 6))

# 데이터: 평균±표준편차
ax.errorbar(counts_arr, means, yerr=stds, fmt='o', color='#2E86C1',
            markersize=7, capsize=4, label='데이터 (평균±표준편차)', zorder=3)

# 피팅 곡선들
N_fine = np.linspace(0, counts_arr.max(), 200)
colors = {'linear': '#E74C3C', 'sqrt': '#27AE60',
          'log':    '#F39C12', 'power': '#8E44AD'}
for name, (func, popt, label, r2) in fits.items():
    ax.plot(N_fine, func(N_fine, *popt), '--',
            color=colors[name], lw=2,
            label=f"{name}: {label}  ($R^2$={r2:.4f})")

ax.set_xlabel("공 개수 N", fontsize=12)
ax.set_ylabel("RMS 에너지", fontsize=12)
ax.set_title("공 개수와 음향 에너지의 관계", fontsize=13, weight='bold')
ax.legend(loc='best', fontsize=9)
ax.grid(alpha=0.3)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig("energy_fit.png", dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("그림 저장: energy_fit.png")

# 로그-로그 산점도
fig, ax = plt.subplots(figsize=(8, 5))
nonzero = counts_arr > 0
ax.errorbar(counts_arr[nonzero], means[nonzero], yerr=stds[nonzero],
            fmt='o', color='#2E86C1', markersize=7, capsize=4)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel("공 개수 N (로그 척도)", fontsize=12)
ax.set_ylabel("RMS 에너지 (로그 척도)", fontsize=12)
ax.set_title("로그–로그 산점도", fontsize=13, weight='bold')
ax.grid(alpha=0.3, which='both')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
if "power" in fits:
    k = fits["power"][1][1]
    ax.text(0.05, 0.95, f"거듭제곱 지수 k ≈ {k:.3f}",
            transform=ax.transAxes, va='top', fontsize=11,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

plt.tight_layout()
plt.savefig("energy_loglog.png", dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("그림 저장: energy_loglog.png")