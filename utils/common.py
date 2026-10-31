"""Small helpers shared by train.py / test.py / dummy_testing.py."""
import math
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

# allow `from audio_dataset import ...` and `from models import ...` when run from anywhere
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from audio_dataset import AudioMetadataDataset  # noqa: E402
from models import Rawformer_S                  # noqa: E402


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def grl_lambda_schedule(epoch: int, epochs: int, max_lambda: float) -> float:
    """DANN-style ramp 0 -> max_lambda (notebook: MAX_GRL_LAMBDA schedule)."""
    progress = (epoch - 1) / max(epochs - 1, 1)
    return max_lambda * (2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0)


def build_datasets(sys_cfg, exp_cfg):
    """TRAIN creates the label maps; DEV/TEST reuse them (open-set)."""
    train_ds = AudioMetadataDataset(
        root_dir=sys_cfg.path_train, csv_path=sys_cfg.csv_train,
        sample_rate=exp_cfg.sample_rate, duration_sec=exp_cfg.train_duration_sec,
        random_crop=True)
    kw = dict(model_to_idx=train_ds.model_to_idx, language_to_idx=train_ds.language_to_idx,
              sample_rate=exp_cfg.sample_rate, duration_sec=exp_cfg.test_duration_sec,
              random_crop=False)
    val_ds = AudioMetadataDataset(root_dir=sys_cfg.path_dev, csv_path=sys_cfg.csv_dev, **kw)
    test_ds = AudioMetadataDataset(root_dir=sys_cfg.path_test, csv_path=sys_cfg.csv_test, **kw)
    return train_ds, val_ds, test_ds


def build_loaders(train_ds, val_ds, test_ds, exp_cfg, num_workers=0):
    train_loader = DataLoader(train_ds, batch_size=exp_cfg.batch_size, shuffle=True,
                              num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=exp_cfg.batch_size, shuffle=False,
                            num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=exp_cfg.batch_size, shuffle=False,
                             num_workers=num_workers)
    return train_loader, val_loader, test_loader


def build_model(exp_cfg, num_model_classes, num_language_classes, device):
    return Rawformer_S(
        device=device,
        transformer_hidden=exp_cfg.transformer_hidden,
        sample_rate=exp_cfg.sample_rate,
        num_model_classes=num_model_classes,
        num_language_classes=num_language_classes,
        grl_lambda=exp_cfg.lambda_,
    ).to(device)
