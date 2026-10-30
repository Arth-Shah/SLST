"""Open-set prediction via cosine similarity to class prototypes.
A sample is 'unknown' (-1) if its best cosine similarity < threshold.
(Assumption: the checkpoint's thresholds are applied to cosine similarity.)"""
import torch
import torch.nn.functional as F


def open_set_predict(embeddings, prototypes, threshold):
    sim = F.normalize(embeddings, dim=-1) @ F.normalize(prototypes, dim=-1).T
    score, pred = sim.max(dim=-1)
    pred = torch.where(score >= threshold, pred, torch.full_like(pred, -1))
    return pred, score


def open_set_metrics(pred, target):
    """target == -1 marks unknown samples."""
    known, unk = target >= 0, target < 0
    kid = (pred[known] == target[known]).float().mean().item() if known.any() else float("nan")
    urej = (pred[unk] == -1).float().mean().item() if unk.any() else float("nan")
    return {"known_identification": kid, "unknown_rejection": urej,
            "open_set_score": (kid + urej) / 2}   # mean of the two, as in the checkpoint
