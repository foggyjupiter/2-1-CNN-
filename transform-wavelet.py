import os
import glob
import numpy as np
from acoustic_common import FEATURES, load_audio, COUNTS

INPUT_DIR = "data-all-clean"
OUTPUT_DIR = "wavelet-scalograms"
FEATURE = "wavelet"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fn = FEATURES[FEATURE]
    for p in sorted(glob.glob(os.path.join(INPUT_DIR, "*"))):
        name = os.path.splitext(os.path.basename(p))[0]
        if '-' not in name:
            continue
        if int(name.split('-')[0]) not in COUNTS:
            continue
        np.save(os.path.join(OUTPUT_DIR, name + ".npy"), fn(load_audio(p)))
        print("saved:", name)


if __name__ == "__main__":
    main()
