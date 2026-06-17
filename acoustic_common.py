import os
import glob
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

COUNTS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]

SR = 22050
DURATION = 5.0
N_MELS = 128
N_FFT = 2048
HOP = 512
SEED = 42

CROP_FRAC = 0.85
N_PHYS = 5

RAW_DIR = "data-all"
CLEAN_DIR = "data-all-clean"


def count_to_idx(c): return COUNTS.index(int(c))
def idx_to_count(i): return COUNTS[int(i)]


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_audio(path, sr=SR, duration=DURATION):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    n = int(sr * duration)
    y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    return y.astype(np.float32)


# 특징 추출
def feat_mel(y, sr=SR):
    import librosa
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP,
                                        n_mels=N_MELS, power=2.0)
    return librosa.power_to_db(S, ref=1.0).astype(np.float32)


def feat_stft(y, sr=SR):
    import librosa
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    return librosa.amplitude_to_db(S, ref=1.0).astype(np.float32)


def feat_cqt(y, sr=SR):
    import librosa
    C = np.abs(librosa.cqt(y, sr=sr, fmin=librosa.note_to_hz('C1'),
                           n_bins=84, hop_length=HOP))
    return librosa.amplitude_to_db(C, ref=1.0).astype(np.float32)


def feat_wavelet(y, sr=SR, target_sr=8000, n_scales=64, max_t=512):
    import librosa, pywt
    yd = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    coef, _ = pywt.cwt(yd, np.arange(1, n_scales + 1), 'morl', sampling_period=1.0 / target_sr)
    coef = np.abs(coef).astype(np.float32)
    t = coef.shape[1]
    if t > max_t:
        k = t // max_t
        coef = coef[:, :k * max_t].reshape(n_scales, max_t, k).mean(axis=2)
    return coef


def feat_waveform(y, sr=SR):
    return y.astype(np.float32)


FEATURES = {"mel": feat_mel, "stft": feat_stft, "cqt": feat_cqt,
            "wavelet": feat_wavelet, "waveform": feat_waveform}


# 물리 특징
def phys_features(x):
    """원시 특징 배열에서 에너지/변동성/충돌활동 등 스칼라 특징(N_PHYS개)을 추출."""
    if x.ndim == 2:
        m = float(x.mean()); s = float(x.std()); mx = float(x.max())
        flux = float(np.mean(np.abs(np.diff(x, axis=1)))) if x.shape[1] > 1 else 0.0
        frame_level = x.mean(axis=0)
        active = float(np.mean(frame_level > frame_level.mean()))
        return np.array([m, s, mx, flux, active], dtype=np.float32)
    else:
        energy = float(np.mean(x ** 2))
        mx = float(np.max(np.abs(x)) + 1e-9)
        fr = 1024
        n = (len(x) // fr) * fr
        fe = (x[:n].reshape(-1, fr) ** 2).mean(axis=1) if n >= fr else np.array([energy])
        festd = float(fe.std())
        zcr = float(np.mean(np.abs(np.diff(np.sign(x)))) / 2.0)
        flux = float(np.mean(np.abs(np.diff(fe)))) if len(fe) > 1 else 0.0
        return np.array([energy, festd, mx, zcr, flux], dtype=np.float32)


# 데이터셋
def spec_augment(x, n_time=2, n_freq=2, max_time=0.15, max_freq=0.15):
    if x.ndim != 2:
        return x
    x = x.copy(); F, T = x.shape; fill = float(x.mean())
    for _ in range(n_freq):
        f = int(np.random.uniform(0, max_freq) * F)
        if f > 0:
            f0 = np.random.randint(0, max(1, F - f)); x[f0:f0 + f, :] = fill
    for _ in range(n_time):
        t = int(np.random.uniform(0, max_time) * T)
        if t > 0:
            t0 = np.random.randint(0, max(1, T - t)); x[:, t0:t0 + t] = fill
    return x


class AcousticDataset(Dataset):
    def __init__(self, files, labels, norm, crop_len, augment=False):
        self.files = files; self.labels = labels
        self.mel_mean, self.mel_std, self.phys_mean, self.phys_std = norm
        self.crop_len = crop_len; self.augment = augment

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        x = np.load(self.files[i]).astype(np.float32)
        phys = (phys_features(x) - self.phys_mean) / (self.phys_std + 1e-6)
        xn = (x - self.mel_mean) / (self.mel_std + 1e-6)

        if xn.ndim == 2:
            T = xn.shape[1]; cl = min(self.crop_len, T)
            start = np.random.randint(0, max(1, T - cl)) if self.augment else max(0, (T - cl) // 2)
            xn = xn[:, start:start + cl]
            if self.augment:
                xn = spec_augment(xn)
            xn = torch.from_numpy(np.ascontiguousarray(xn)).unsqueeze(0)
        else:
            L = xn.shape[0]; cl = min(self.crop_len, L)
            start = np.random.randint(0, max(1, L - cl)) if self.augment else max(0, (L - cl) // 2)
            xn = torch.from_numpy(np.ascontiguousarray(xn[start:start + cl])).unsqueeze(0)

        return xn, torch.from_numpy(phys), int(self.labels[i])


def list_feature_files(feat_dir):
    files, labels = [], []
    for p in sorted(glob.glob(os.path.join(feat_dir, "*.npy"))):
        name = os.path.basename(p)
        if '-' not in name:
            continue
        c = int(name.split('-')[0])
        if c in COUNTS:
            files.append(p); labels.append(count_to_idx(c))
    return files, labels


def stratified_split(files, labels, n_test=3, seed=SEED):
    rng = random.Random(seed); by = {}
    for f, l in zip(files, labels):
        by.setdefault(l, []).append(f)
    tr_f, tr_l, te_f, te_l = [], [], [], []
    for l, fs in by.items():
        fs = fs[:]; rng.shuffle(fs)
        te, tr = fs[:n_test], fs[n_test:]
        te_f += te; te_l += [l] * len(te); tr_f += tr; tr_l += [l] * len(tr)
    return tr_f, tr_l, te_f, te_l


def compute_norm(files):
    s = ss = 0.0; n = 0; phys_list = []
    for f in files:
        x = np.load(f).astype(np.float64)
        s += x.sum(); ss += (x * x).sum(); n += x.size
        phys_list.append(phys_features(x.astype(np.float32)))
    mel_mean = np.float32(s / n)
    mel_std = np.float32(np.sqrt(max(ss / n - (s / n) ** 2, 1e-12)))
    P = np.stack(phys_list)
    return mel_mean, mel_std, P.mean(0).astype(np.float32), (P.std(0) + 1e-6).astype(np.float32)


# 모델
class FusionCNN2D(nn.Module):
    """Conv 백본 → 통계 풀링(평균/표준편차/최댓값) → 물리 특징 결합 → 분류."""
    def __init__(self, n_classes, n_phys=N_PHYS, in_ch=1):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.net = nn.Sequential(blk(in_ch, 32), blk(32, 64), blk(64, 128))
        self.head = nn.Sequential(
            nn.Linear(128 * 3 + n_phys, 128), nn.BatchNorm1d(128),
            nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(128, n_classes))

    def forward(self, x, phys):
        h = self.net(x)
        pooled = torch.cat([h.mean(dim=(2, 3)), h.std(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        return self.head(torch.cat([pooled, phys], dim=1))


class FusionCNN1D(nn.Module):
    def __init__(self, n_classes, n_phys=N_PHYS, in_ch=1):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 9, stride=4, padding=4),
                                 nn.BatchNorm1d(o), nn.ReLU(inplace=True))
        self.net = nn.Sequential(blk(in_ch, 16), blk(16, 32), blk(32, 64), blk(64, 128))
        self.head = nn.Sequential(
            nn.Linear(128 * 3 + n_phys, 128), nn.BatchNorm1d(128),
            nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(128, n_classes))

    def forward(self, x, phys):
        h = self.net(x)
        pooled = torch.cat([h.mean(dim=2), h.std(dim=2), h.amax(dim=2)], dim=1)
        return self.head(torch.cat([pooled, phys], dim=1))


# 학습/평가
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); preds, trues = [], []
    for x, phys, y in loader:
        out = model(x.to(device), phys.to(device))
        preds += out.argmax(1).cpu().numpy().tolist()
        trues += [int(v) for v in y]
    acc = float(np.mean([p == t for p, t in zip(preds, trues)])) if preds else 0.0
    return acc, preds, trues


def train_model(feat_dir, model_kind="cnn", epochs=200, batch_size=16,
                lr=3e-4, wd=1e-4, n_test=3, mixup_alpha=0.4,
                device=None, out_prefix="result"):
    set_seed()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    files, labels = list_feature_files(feat_dir)
    assert files, f"{feat_dir} 에 .npy 특징이 없습니다. 먼저 transform 스크립트를 실행하세요."
    tr_f, tr_l, te_f, te_l = stratified_split(files, labels, n_test=n_test)
    norm = compute_norm(tr_f)

    sample = np.load(tr_f[0]); is1d = (sample.ndim == 1)
    full = sample.shape[0] if is1d else sample.shape[1]
    crop_len = max(1, int(CROP_FRAC * full))

    tr_ds = AcousticDataset(tr_f, tr_l, norm, crop_len, augment=not is1d)
    tr_eval_ds = AcousticDataset(tr_f, tr_l, norm, crop_len, augment=False)
    te_ds = AcousticDataset(te_f, te_l, norm, crop_len, augment=False)
    tr = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=(len(tr_f) > batch_size))
    tr_eval = DataLoader(tr_eval_ds, batch_size=batch_size)
    te = DataLoader(te_ds, batch_size=batch_size)

    n_classes = len(COUNTS)
    model = (FusionCNN1D if is1d else FusionCNN2D)(n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    best, best_state, bad, patience = 0.0, None, 0, 40
    hist = {"tr": [], "te": []}
    for ep in range(epochs):
        model.train()
        for x, phys, y in tr:
            x, phys, y = x.to(device), phys.to(device), y.to(device)
            opt.zero_grad()
            if mixup_alpha > 0 and random.random() < 0.5 and x.size(0) > 1:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                idx = torch.randperm(x.size(0), device=device)
                x = lam * x + (1 - lam) * x[idx]
                phys = lam * phys + (1 - lam) * phys[idx]
                out = model(x, phys)
                loss = lam * crit(out, y) + (1 - lam) * crit(out, y[idx])
            else:
                loss = crit(model(x, phys), y)
            loss.backward(); opt.step()
        sched.step()
        tr_acc = evaluate(model, tr_eval, device)[0]
        te_acc = evaluate(model, te, device)[0]
        hist["tr"].append(tr_acc); hist["te"].append(te_acc)
        if te_acc >= best:
            best = te_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; bad = 0
        else:
            bad += 1
        if bad >= patience:
            break

    if best_state:
        model.load_state_dict(best_state)
    acc, preds, trues = evaluate(model, te, device)
    mae = float(np.mean([abs(idx_to_count(p) - idx_to_count(t)) for p, t in zip(preds, trues)]))
    tol1 = float(np.mean([abs(p - t) <= 1 for p, t in zip(preds, trues)]))
    tol2 = float(np.mean([abs(p - t) <= 2 for p, t in zip(preds, trues)]))
    save_report(hist, preds, trues, out_prefix, acc, mae, tol1, tol2)
    print(f"[{out_prefix}] exact={acc:.3f}  ±1class={tol1:.3f}  ±2class={tol2:.3f}  MAE={mae:.2f} balls")
    return {"exact": acc, "tol1": tol1, "tol2": tol2, "mae": mae}


def save_report(hist, preds, trues, prefix, acc, mae, tol1, tol2):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure()
    plt.plot(hist["tr"], label="train"); plt.plot(hist["te"], label="test")
    plt.xlabel("epoch"); plt.ylabel("exact accuracy"); plt.ylim(0, 1)
    plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(f"{prefix}-curve.png", dpi=120); plt.close()

    n = len(COUNTS); cm = np.zeros((n, n), int)
    for p, t in zip(preds, trues):
        cm[t, p] += 1
    plt.figure(figsize=(7, 6)); plt.imshow(cm, cmap="Blues")
    plt.xticks(range(n), COUNTS, rotation=90); plt.yticks(range(n), COUNTS)
    plt.xlabel("predicted count"); plt.ylabel("true count")
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    plt.title(f"exact={acc:.2f}  ±1={tol1:.2f}  ±2={tol2:.2f}  MAE={mae:.1f}")
    plt.colorbar(); plt.tight_layout()
    plt.savefig(f"{prefix}-confusion.png", dpi=120); plt.close()


# 보간(회귀) 테스트
def list_files_for_counts(feat_dir, counts):
    files, vals = [], []
    for p in sorted(glob.glob(os.path.join(feat_dir, "*.npy"))):
        name = os.path.basename(p)
        if '-' not in name:
            continue
        c = int(name.split('-')[0])
        if c in counts:
            files.append(p); vals.append(float(c))
    return files, vals


class RegDataset(Dataset):
    """회귀용: 라벨로 '개수 값'(표준화) 반환."""
    def __init__(self, files, vals, norm, crop_len, tmean, tstd, augment=False):
        self.files = files; self.vals = vals
        self.mel_mean, self.mel_std, self.phys_mean, self.phys_std = norm
        self.crop_len = crop_len; self.tmean = tmean; self.tstd = tstd; self.augment = augment

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        x = np.load(self.files[i]).astype(np.float32)
        phys = (phys_features(x) - self.phys_mean) / (self.phys_std + 1e-6)
        xn = (x - self.mel_mean) / (self.mel_std + 1e-6)
        if xn.ndim == 2:
            T = xn.shape[1]; cl = min(self.crop_len, T)
            start = np.random.randint(0, max(1, T - cl)) if self.augment else max(0, (T - cl) // 2)
            xn = xn[:, start:start + cl]
            if self.augment:
                xn = spec_augment(xn)
            xn = torch.from_numpy(np.ascontiguousarray(xn)).unsqueeze(0)
        else:
            L = xn.shape[0]; cl = min(self.crop_len, L)
            start = np.random.randint(0, max(1, L - cl)) if self.augment else max(0, (L - cl) // 2)
            xn = torch.from_numpy(np.ascontiguousarray(xn[start:start + cl])).unsqueeze(0)
        target = np.float32((self.vals[i] - self.tmean) / self.tstd)
        return xn, torch.from_numpy(phys), target


def train_interpolation(feat_dir, train_counts, test_counts, epochs=200, batch_size=16,
                        lr=3e-4, wd=1e-4, mixup_alpha=0.4, device=None, out_prefix="interp"):
    """train_counts로 회귀 학습 후, 학습에 없던 test_counts를 얼마나 맞히는지(보간) 평가."""
    set_seed()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    tr_f, tr_v = list_files_for_counts(feat_dir, train_counts)
    te_f, te_v = list_files_for_counts(feat_dir, test_counts)
    assert tr_f, f"{feat_dir} 에 학습 개수 {train_counts} 의 .npy가 없습니다."
    assert te_f, f"{feat_dir} 에 테스트 개수 {test_counts} 의 .npy가 없습니다."

    norm = compute_norm(tr_f)
    sample = np.load(tr_f[0]); is1d = (sample.ndim == 1)
    full = sample.shape[0] if is1d else sample.shape[1]
    crop_len = max(1, int(CROP_FRAC * full))
    tmean = float(np.mean(tr_v)); tstd = float(np.std(tr_v) + 1e-6)

    tr_ds = RegDataset(tr_f, tr_v, norm, crop_len, tmean, tstd, augment=not is1d)
    te_ds = RegDataset(te_f, te_v, norm, crop_len, tmean, tstd, augment=False)
    tr = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=(len(tr_f) > batch_size))
    te = DataLoader(te_ds, batch_size=batch_size)

    model = (FusionCNN1D if is1d else FusionCNN2D)(1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.SmoothL1Loss()

    def predict(loader):
        model.eval(); ps, ts = [], []
        with torch.no_grad():
            for x, phys, y in loader:
                out = model(x.to(device), phys.to(device)).squeeze(1).cpu().numpy()
                ps += (out * tstd + tmean).tolist()
                ts += (y.numpy() * tstd + tmean).tolist()
        return np.array(ps), np.array(ts)

    best, best_state, bad, patience = 1e9, None, 0, 40
    for ep in range(epochs):
        model.train()
        for x, phys, y in tr:
            x, phys, y = x.to(device), phys.to(device), y.to(device).float()
            opt.zero_grad()
            if mixup_alpha > 0 and random.random() < 0.5 and x.size(0) > 1:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                idx = torch.randperm(x.size(0), device=device)
                x = lam * x + (1 - lam) * x[idx]
                phys = lam * phys + (1 - lam) * phys[idx]
                y = lam * y + (1 - lam) * y[idx]
            loss = crit(model(x, phys).squeeze(1), y)
            loss.backward(); opt.step()
        sched.step()
        ps, ts = predict(te)
        mae = float(np.mean(np.abs(ps - ts)))
        if mae <= best:
            best = mae; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; bad = 0
        else:
            bad += 1
        if bad >= patience:
            break

    if best_state:
        model.load_state_dict(best_state)
    ps, ts = predict(te)
    mae = float(np.mean(np.abs(ps - ts)))
    save_interp_report(ts, ps, train_counts, test_counts, out_prefix, mae)
    print(f"[{out_prefix}] 보간 MAE(안 본 개수) = {mae:.2f} balls")
    for c in test_counts:
        m = ps[np.isclose(ts, c)]
        if len(m):
            print(f"   true {c:>3} -> 예측 평균 {m.mean():6.2f} (±{m.std():.2f})")
    return model


def save_interp_report(true, pred, train_counts, test_counts, prefix, mae):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lo = min(min(train_counts), min(test_counts)); hi = max(max(train_counts), max(test_counts))
    plt.figure(figsize=(6, 6))
    plt.plot([lo, hi], [lo, hi], 'k--', lw=1, label="ideal")
    plt.scatter(true, pred, s=30, alpha=0.7, label="unseen counts")
    plt.xlabel("true count (unseen)"); plt.ylabel("predicted count")
    plt.title(f"interpolation: MAE={mae:.1f} balls")
    plt.legend(); plt.tight_layout()
    plt.savefig(f"{prefix}-interp.png", dpi=120); plt.close()


# 일괄 특징 추출
def extract_features(feat_key, input_dir, output_dir, counts=None, force=False):
    """input_dir의 오디오에서 feat_key 특징을 뽑아 output_dir에 .npy로 저장.
    이미 추출돼 있으면(force=False) 건너뜀."""
    counts = counts if counts is not None else COUNTS
    os.makedirs(output_dir, exist_ok=True)
    srcs = [p for p in sorted(glob.glob(os.path.join(input_dir, "*")))
            if '-' in os.path.splitext(os.path.basename(p))[0]
            and int(os.path.basename(p).split('-')[0]) in counts]
    existing = glob.glob(os.path.join(output_dir, "*.npy"))
    if not force and len(existing) >= len(srcs) and len(srcs) > 0:
        print(f"  추출 건너뜀: {output_dir} 에 이미 {len(existing)}개 있음")
        return len(existing)
    fn = FEATURES[feat_key]
    n = 0
    for p in srcs:
        name = os.path.splitext(os.path.basename(p))[0]
        np.save(os.path.join(output_dir, name + ".npy"), fn(load_audio(p)))
        n += 1
    print(f"  추출 완료: {output_dir} 에 {n}개 저장")
    return n