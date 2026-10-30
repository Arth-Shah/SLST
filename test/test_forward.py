import pytest
import torch
from models import build_model
from utils import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/config.yaml")


def test_forward_shapes(cfg):
    model = build_model(cfg).eval()
    n = int(cfg["data"]["sample_rate"] * cfg["data"]["segment_seconds"])
    with torch.no_grad():
        out = model(torch.randn(2, n))
    assert out["model_logits"].shape == (2, cfg["model"]["num_model_classes"])
    assert out["language_logits"].shape == (2, cfg["model"]["num_language_classes"])
    assert out["embedding"].shape == (2, cfg["model"]["d_model"])
    assert torch.isfinite(out["model_logits"]).all()


def test_sequence_fits_positional_embedding(cfg):
    model = build_model(cfg).eval()
    n = int(cfg["data"]["sample_rate"] * cfg["data"]["segment_seconds"])
    with torch.no_grad():
        tokens = model.front_end(torch.randn(1, n))
    assert tokens.size(1) <= cfg["model"]["max_len"], "adjust sinc_stride / time_pool in config"


def test_gradient_reversal():
    from models.li_win import grad_reverse
    x = torch.ones(3, requires_grad=True)
    grad_reverse(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))
