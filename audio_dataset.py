"""Manifest-driven dataset. CSV columns: filename, model, language.
Labels not found in model_to_idx / language_to_idx are mapped to the explicit
UNKNOWN_MODEL / UNKNOWN_LANGUAGE ids and flagged with *_is_unknown = 1 (open-set)."""
import os
import random

import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio


class AudioMetadataDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        root_dir,
        csv_path,
        sample_rate=16000,
        duration_sec=2,
        model_to_idx=None,
        language_to_idx=None,
        random_crop=True
    ):
        # random_crop=True  -> random 2/8 s window (use for TRAIN)
        # random_crop=False -> always the first window (deterministic; use for DEV/TEST)
        self.random_crop = random_crop
        self.root_dir = root_dir
        self.sample_rate = sample_rate
        self.duration_sec = duration_sec

        # ----------------------------------------------------
        # Read metadata
        # ----------------------------------------------------
        self.df = pd.read_csv(csv_path)

        # ----------------------------------------------------
        # TRAIN creates the known mappings
        # DEV/TEST receive the TRAIN mappings
        # ----------------------------------------------------
        if model_to_idx is None:

            models = sorted(
                self.df["model"].dropna().unique()
            )

            self.model_to_idx = {
                model: idx
                for idx, model in enumerate(models)
            }

        else:
            self.model_to_idx = model_to_idx

        if language_to_idx is None:

            languages = sorted(
                self.df["language"].dropna().unique()
            )

            self.language_to_idx = {
                lang: idx
                for idx, lang in enumerate(languages)
            }

        else:
            self.language_to_idx = language_to_idx

        # ----------------------------------------------------
        # Explicit UNKNOWN IDs
        # ----------------------------------------------------

        self.UNKNOWN_MODEL = len(self.model_to_idx)
        self.UNKNOWN_LANGUAGE = len(self.language_to_idx)

        # ----------------------------------------------------
        # Reverse mappings
        # ----------------------------------------------------

        self.idx_to_model = {
            idx: model
            for model, idx in self.model_to_idx.items()
        }

        self.idx_to_model[self.UNKNOWN_MODEL] = "UNKNOWN_MODEL"

        self.idx_to_language = {
            idx: lang
            for lang, idx in self.language_to_idx.items()
        }

        self.idx_to_language[self.UNKNOWN_LANGUAGE] = "UNKNOWN_LANGUAGE"

        # ----------------------------------------------------
        # Print information
        # ----------------------------------------------------

        print(f"\n📁 Loaded {len(self.df)} files")
        print(f"   Root: {root_dir}")

        print(
            f"   Known models: "
            f"{len(self.model_to_idx)}"
        )

        print(
            f"   Known languages: "
            f"{len(self.language_to_idx)}"
        )

        print(
            f"   UNKNOWN_MODEL ID: "
            f"{self.UNKNOWN_MODEL}"
        )

        print(
            f"   UNKNOWN_LANGUAGE ID: "
            f"{self.UNKNOWN_LANGUAGE}"
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        # ====================================================
        # AUDIO
        # ====================================================

        filename = row["filename"]

        path = os.path.join(
            self.root_dir,
            filename
        )

        if not os.path.exists(path):
            raise FileNotFoundError(path)

        wav_np, sr = sf.read(path)

        # Stereo -> mono
        if wav_np.ndim > 1:
            wav_np = wav_np.mean(axis=1)

        wav = torch.tensor(
            wav_np,
            dtype=torch.float32
        ).unsqueeze(0)

        # Resample
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(
                wav,
                sr,
                self.sample_rate
            )

        # Crop / pad
        num_samples = int(
            self.sample_rate *
            self.duration_sec
        )

        if wav.size(1) > num_samples:

            if self.random_crop:
                start = random.randint(
                    0,
                    wav.size(1) - num_samples
                )
            else:
                start = 0

            wav = wav[
                :,
                start:start + num_samples
            ]

        elif wav.size(1) < num_samples:

            wav = F.pad(
                wav,
                (0, num_samples - wav.size(1))
            )

        # ====================================================
        # MODEL LABEL
        # ====================================================

        model_name = row["model"]

        if model_name in self.model_to_idx:

            model_label = self.model_to_idx[
                model_name
            ]

            model_is_unknown = 0

        else:

            model_label = self.UNKNOWN_MODEL
            model_is_unknown = 1

        # ====================================================
        # LANGUAGE LABEL
        # ====================================================

        language_name = row["language"]

        if language_name in self.language_to_idx:

            language_label = self.language_to_idx[
                language_name
            ]

            language_is_unknown = 0

        else:

            language_label = self.UNKNOWN_LANGUAGE
            language_is_unknown = 1

        # ====================================================
        # RETURN
        # ====================================================

        return (
            wav.squeeze(0),

            torch.tensor(
                model_label,
                dtype=torch.long
            ),

            torch.tensor(
                language_label,
                dtype=torch.long
            ),

            torch.tensor(
                model_is_unknown,
                dtype=torch.long
            ),

            torch.tensor(
                language_is_unknown,
                dtype=torch.long
            )
        )