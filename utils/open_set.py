"""Open-set (prototype + distance threshold) utilities from the notebook."""
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


@torch.no_grad()
def collect_embeddings(model, loader, device, pre, desc="Extracting embeddings", max_batches=None):
    """Returns L2-normalised (model_emb, model_lbl, model_unk, lang_emb, lang_lbl, lang_unk)."""
    model.eval()
    m_e, m_l, m_u, l_e, l_l, l_u = [], [], [], [], [], []
    for i, (wav, model_label, language_label, model_unknown, language_unknown) in enumerate(
            tqdm(loader, desc=desc, leave=False)):
        if max_batches is not None and i >= max_batches:
            break
        wav = pre(wav.to(device))
        model_emb, _, language_emb, _ = model(wav, return_embedding=True)
        m_e.append(F.normalize(model_emb, p=2, dim=1).cpu())
        l_e.append(F.normalize(language_emb, p=2, dim=1).cpu())
        m_l.append(model_label.cpu()); m_u.append(model_unknown.cpu())
        l_l.append(language_label.cpu()); l_u.append(language_unknown.cpu())
    return (torch.cat(m_e), torch.cat(m_l), torch.cat(m_u).bool(),
            torch.cat(l_e), torch.cat(l_l), torch.cat(l_u).bool())


def build_prototypes(embeddings, labels, is_unknown, num_classes):
    """One L2-normalised mean embedding per known class."""
    prototypes = []
    for class_id in range(num_classes):
        mask = (labels == class_id) & (~is_unknown)
        if not mask.any():
            raise ValueError(f"No training embeddings for class {class_id}")
        proto = embeddings[mask].mean(dim=0)
        prototypes.append(F.normalize(proto.unsqueeze(0), p=2, dim=1).squeeze(0))
    return torch.stack(prototypes)


def minimum_cosine_distance(embeddings, prototypes):
    """Distance = 1 - cosine similarity (inputs already normalised)."""
    distances = 1.0 - embeddings @ prototypes.T
    min_distances, nearest_class = distances.min(dim=1)
    return min_distances, nearest_class


def select_threshold(dev_distances, dev_is_unknown, fallback_percentile=95.0):
    """Balanced-accuracy threshold: known accepted if dist <= t, unknown rejected if dist > t.

    If DEV has no known or no unknown samples the notebook raised ValueError;
    here we fall back to the `fallback_percentile` of known distances so a
    training run does not crash (returned score is NaN in that case).
    """
    known_dist = dev_distances[~dev_is_unknown]
    unknown_dist = dev_distances[dev_is_unknown]

    if len(known_dist) == 0 or len(unknown_dist) == 0:
        base = known_dist if len(known_dist) else dev_distances
        return float(np.percentile(base.numpy(), fallback_percentile)), float("nan")

    values = np.sort(dev_distances.numpy())
    thresholds = np.concatenate([[values[0] - 1e-7], (values[:-1] + values[1:]) / 2,
                                 [values[-1] + 1e-7]])
    best_t, best_s = None, -1.0
    for t in thresholds:
        acc = (known_dist <= t).float().mean().item()
        rej = (unknown_dist > t).float().mean().item()
        s = (acc + rej) / 2
        if s > best_s:
            best_s, best_t = s, float(t)
    return best_t, best_s


@torch.no_grad()
def predict_open_set(model, loader, device, pre, model_prototypes, model_threshold,
                     language_prototypes, language_threshold, desc="Testing"):
    """Runs both detectors; prediction == -1 means 'rejected as unknown'."""
    model.eval()
    model_prototypes = model_prototypes.to(device)
    language_prototypes = language_prototypes.to(device)
    out = {k: [] for k in ["m_lbl", "m_unk", "m_pred", "m_dist", "l_lbl", "l_unk", "l_pred", "l_dist"]}

    for wav, m_lbl, l_lbl, m_unk, l_unk in tqdm(loader, desc=desc, leave=False):
        wav = pre(wav.to(device))
        m_emb, _, l_emb, _ = model(wav, return_embedding=True)

        m_emb = F.normalize(m_emb, p=2, dim=1)
        m_min, m_near = (1.0 - m_emb @ model_prototypes.T).min(dim=1)
        m_pred = m_near.clone(); m_pred[m_min > model_threshold] = -1

        l_emb = F.normalize(l_emb, p=2, dim=1)
        l_min, l_near = (1.0 - l_emb @ language_prototypes.T).min(dim=1)
        l_pred = l_near.clone(); l_pred[l_min > language_threshold] = -1

        out["m_lbl"].append(m_lbl.numpy()); out["m_unk"].append(m_unk.bool().numpy())
        out["m_pred"].append(m_pred.cpu().numpy()); out["m_dist"].append(m_min.cpu().numpy())
        out["l_lbl"].append(l_lbl.numpy()); out["l_unk"].append(l_unk.bool().numpy())
        out["l_pred"].append(l_pred.cpu().numpy()); out["l_dist"].append(l_min.cpu().numpy())

    return {k: np.concatenate(v) for k, v in out.items()}
