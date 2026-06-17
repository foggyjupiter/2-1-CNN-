# 단순 CNN, STFT 스펙트로그램(mfcc-diagram) 입력.
from acoustic_common import train_model

if __name__ == "__main__":
    train_model(feat_dir="mfcc-diagram", model_kind="cnn",
                out_prefix="result-mfcc")
