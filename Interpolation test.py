from acoustic_common import train_interpolation
# 학습 격자: 10단위 (총 11개)
TRAIN_COUNTS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
# 미관측 평가 라벨: 학습 격자 사이의 5단위 (총 10개)
TEST_COUNTS = [5, 15, 25, 35, 45, 55, 65, 75, 85, 95]

if __name__ == "__main__":
    train_interpolation("mel-spectrograms", TRAIN_COUNTS, TEST_COUNTS,
                        out_prefix="interp")