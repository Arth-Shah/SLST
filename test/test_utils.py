import torch
from utils import open_set_predict, open_set_metrics


def test_open_set_rejects_far_samples():
    protos = torch.eye(3)
    emb = torch.tensor([[1., 0, 0], [0.1, 0.1, 0.1]])
    pred, _ = open_set_predict(emb, protos, threshold=0.9)
    assert pred.tolist() == [0, -1]


def test_open_set_metrics():
    m = open_set_metrics(torch.tensor([0, 1, -1, 2]), torch.tensor([0, 2, -1, -1]))
    assert m["known_identification"] == 0.5 and m["unknown_rejection"] == 0.5 and m["open_set_score"] == 0.5
