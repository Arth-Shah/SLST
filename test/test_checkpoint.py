"""Checks that the code architecture matches checkpoints/LI_WIN.pth key-for-key and shape-for-shape."""
import os
import pytest
import torch
from models import build_model
from utils import load_config

CKPT = "checkpoints/LI_WIN.pth"
pytestmark = pytest.mark.skipif(not os.path.exists(CKPT), reason="checkpoint not found")


def test_state_dict_matches():
    cfg = load_config("config/config.yaml")
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["model_state_dict"]
    mine = build_model(cfg).state_dict()
    missing, unexpected = set(mine) - set(sd), set(sd) - set(mine)
    bad = {k: (tuple(mine[k].shape), tuple(sd[k].shape)) for k in set(mine) & set(sd)
           if mine[k].shape != sd[k].shape}
    assert not (missing or unexpected or bad), \
        f"missing={sorted(missing)[:5]} unexpected={sorted(unexpected)[:5]} shape_mismatch={bad}"


def test_checkpoint_metadata():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    assert ck["num_model_classes"] == len(ck["model_to_idx"]) == 24
    assert ck["num_language_classes"] == len(ck["language_to_idx"]) == 8
    assert ck["model_prototypes"].shape == (24, 64)
