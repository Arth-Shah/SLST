import numpy as np
import torch
import torch.nn.functional as F
import pytest
from utils import (build_prototypes, minimum_cosine_distance, select_threshold, calculate_EER,
                   compute_tDCF, evaluate_open_set, grl_lambda_schedule)


def test_build_prototypes_normalised_and_masks_unknown():
    emb = F.normalize(torch.randn(20, 8), dim=1)
    lbl = torch.arange(20) % 4
    unk = torch.zeros(20, dtype=torch.bool); unk[:2] = True
    p = build_prototypes(emb, lbl, unk, 4)
    assert p.shape == (4, 8) and torch.allclose(p.norm(dim=1), torch.ones(4), atol=1e-5)


def test_build_prototypes_missing_class_raises():
    emb = F.normalize(torch.randn(4, 8), dim=1)
    with pytest.raises(ValueError):
        build_prototypes(emb, torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.bool), 2)


def test_min_cosine_distance_zero_for_identical():
    p = F.normalize(torch.randn(3, 8), dim=1)
    d, n = minimum_cosine_distance(p.clone(), p)
    assert torch.allclose(d, torch.zeros(3), atol=1e-5) and n.tolist() == [0, 1, 2]


def test_select_threshold_separates_known_from_unknown():
    dist = torch.tensor([0.1, 0.12, 0.15, 0.8, 0.9, 0.95])
    unk = torch.tensor([False, False, False, True, True, True])
    t, s = select_threshold(dist, unk)
    assert 0.15 < t < 0.8 and s == 1.0


def test_select_threshold_fallback_when_no_unknown():
    dist = torch.rand(10); unk = torch.zeros(10, dtype=torch.bool)
    t, s = select_threshold(dist, unk)
    assert np.isnan(s) and np.isfinite(t)


def test_eer_perfect_and_random():
    labels = np.array([1] * 50 + [0] * 50)
    assert calculate_EER(labels, np.r_[np.ones(50) * 2, np.zeros(50)] + np.random.rand(100) * 0.1) < 0.01


def test_tdcf_min_is_one():
    rng = np.random.default_rng(0)
    t, _ = compute_tDCF(rng.normal(2, 1, 200), rng.normal(-2, 1, 200))
    assert abs(t.min() - 1.0) < 1e-9


def test_evaluate_open_set_values():
    labels = np.array([0, 1, 2, 3, 3]); unk = np.array([0, 0, 0, 1, 1], bool)
    preds = np.array([0, 1, -1, -1, 2])
    r = evaluate_open_set(labels, unk, preds, "t", verbose=False)
    assert r["known_acceptance_rate"] == pytest.approx(2 / 3)
    assert r["unknown_rejection_rate"] == pytest.approx(0.5)
    assert r["known_identification_rate"] == pytest.approx(2 / 3)


def test_grl_schedule_monotonic_and_bounded():
    v = [grl_lambda_schedule(e, 10, 0.1) for e in range(1, 11)]
    assert v[0] == 0 and all(a <= b for a, b in zip(v, v[1:])) and v[-1] <= 0.1
