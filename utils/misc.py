import random
import numpy as np
import torch


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def get_device(pref="cuda"):
    return torch.device("cuda" if pref == "cuda" and torch.cuda.is_available() else "cpu")
