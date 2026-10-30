"""Manifest-driven dataset. CSV columns: path, model, language.
Labels not found in model_to_idx / language_to_idx become -1 (= unknown / open-set)."""
import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset


class AudioManifestDataset(Dataset):
    def __init__(self, manifest, model_to_idx, language_to_idx, sample_rate=16000,
                 segment_seconds=4.0, train=False):
        self.df = pd.read_csv(manifest)
        self.m2i, self.l2i = model_to_idx, language_to_idx
        self.sr, self.n = sample_rate, int(sample_rate * segment_seconds)
        self.train = train

    def __len__(self):
        return len(self.df)

    def _fix_length(self, wav):
        if wav.numel() < self.n:
            wav = torch.nn.functional.pad(wav, (0, self.n - wav.numel()))
        start = torch.randint(0, wav.numel() - self.n + 1, (1,)).item() if self.train else 0
        return wav[start:start + self.n]

    def __getitem__(self, i):
        row = self.df.iloc[i]
        wav, sr = torchaudio.load(row["path"])
        wav = wav.mean(0)
        if sr != self.sr:
            wav = torchaudio.functional.resample(wav, sr, self.sr)
        wav = self._fix_length(wav)
        return (wav,
                torch.tensor(self.m2i.get(row["model"], -1)),
                torch.tensor(self.l2i.get(row["language"], -1)))
