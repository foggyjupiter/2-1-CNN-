import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from acoustic_common import extract_features, train_model

INPUT_DIR = "data-all-clean"


EXPERIMENTS = [
    ("waveform", "waveform", "waveforms"),
    ("fft",      "stft",     "mfcc-diagram"),
    ("mel",      "mel",      "mel-spectrograms"),
    ("cqt",      "cqt",      "cqt-spectrograms"),
    ("wavelet",  "wavelet",  "wavelet-scalograms"),
]


def main():
    results = []
    for name, feat_key, folder in EXPERIMENTS:
        print(f"\n===== [{name}] 특징 추출 + 학습 =====")
        extract_features(feat_key, INPUT_DIR, folder)
        m = train_model(feat_dir=folder, out_prefix=f"result-{name}")
        results.append((name, m))

    print("\n===== 요약 =====")
    print(f"{'전처리':<10}{'exact':>9}{'±1class':>9}{'±2class':>9}{'MAE':>9}")
    for name, m in results:
        print(f"{name:<10}{m['exact']:>9.3f}{m['tol1']:>9.3f}{m['tol2']:>9.3f}{m['mae']:>9.2f}")

    with open("results-summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature", "exact", "tol1_class", "tol2_class", "mae_balls"])
        for name, m in results:
            w.writerow([name, f"{m['exact']:.4f}", f"{m['tol1']:.4f}",
                        f"{m['tol2']:.4f}", f"{m['mae']:.4f}"])
    print("\nresults-summary.csv 저장")

    names = [n for n, _ in results]
    exact = [m['exact'] for _, m in results]
    tol1 = [m['tol1'] for _, m in results]
    x = range(len(names)); w = 0.38
    plt.figure(figsize=(8, 5))
    plt.bar([i - w / 2 for i in x], exact, width=w, label="exact")
    plt.bar([i + w / 2 for i in x], tol1, width=w, label="±1 class")
    for i, (e, t) in enumerate(zip(exact, tol1)):
        plt.text(i - w / 2, e + 0.01, f"{e:.2f}", ha="center", fontsize=8)
        plt.text(i + w / 2, t + 0.01, f"{t:.2f}", ha="center", fontsize=8)
    plt.xticks(list(x), names); plt.ylim(0, 1.05)
    plt.ylabel("accuracy"); plt.title("전처리별 정확도 비교")
    plt.legend(); plt.tight_layout()
    plt.savefig("results-comparison.png", dpi=120); plt.close()
    print("results-comparison.png 저장")


if __name__ == "__main__":
    main()
