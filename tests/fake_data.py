"""Creates a tiny synthetic dataset in the same layout/CSV format as the real one."""
import os
import numpy as np
import pandas as pd
import soundfile as sf

KNOWN_MODELS = ["m0", "m1", "m2"]
KNOWN_LANGS = ["en", "de"]
UNSEEN_MODEL, UNSEEN_LANG = "m_unseen", "fr"


def _write_split(folder, csv_path, rows, rng):
    os.makedirs(folder, exist_ok=True)
    recs = []
    for i, (m, l) in enumerate(rows):
        sr = 22050 if i % 5 == 0 else 16000          # exercises resampling
        dur = rng.uniform(0.5, 2.5)                    # exercises pad AND crop
        t = np.arange(int(sr * dur)) / sr
        freq = 200 + 100 * (hash(m) % 7) + 40 * (hash(l) % 5)
        wav = 0.3 * np.sin(2 * np.pi * freq * t) + 0.05 * rng.standard_normal(len(t))
        if i % 7 == 0:                                 # exercises stereo -> mono
            wav = np.stack([wav, wav], axis=1)
        fn = f"{os.path.basename(folder)}_{i:03d}.flac"
        sf.write(os.path.join(folder, fn), wav.astype("float32"), sr)
        recs.append({"filename": fn, "model": m, "language": l})
    pd.DataFrame(recs).to_csv(csv_path, index=False)


def make_fake_dataset(root, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    # TRAIN: only known classes (every class present)
    train = [(KNOWN_MODELS[i % 3], KNOWN_LANGS[i % 2]) for i in range(12)]
    # DEV / EVAL: known + unseen model + unseen language (open-set)
    mixed = [(KNOWN_MODELS[i % 3], KNOWN_LANGS[i % 2]) for i in range(6)] + \
            [(UNSEEN_MODEL, KNOWN_LANGS[0]), (KNOWN_MODELS[0], UNSEEN_LANG),
             (UNSEEN_MODEL, UNSEEN_LANG), (UNSEEN_MODEL, UNSEEN_LANG)]
    _write_split(os.path.join(root, "train"), os.path.join(root, "train_metadata.csv"), train, rng)
    _write_split(os.path.join(root, "dev"), os.path.join(root, "dev_metadata.csv"), mixed, rng)
    _write_split(os.path.join(root, "eval"), os.path.join(root, "test_metadata.csv"), mixed, rng)
    return root
