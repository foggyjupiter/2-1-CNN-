from acoustic_common import train_model

if __name__ == "__main__":
    train_model(feat_dir="mel-spectrograms", model_kind="cnn",
                out_prefix="fft", lr=3e-4)
