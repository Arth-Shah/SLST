import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn import metrics

# Reference ASV parameters (official ASVspoof setup) – from notebook
Pfa_asv = 0.0005
Pmiss_asv = 0.05
Pmiss_spoof_asv = 0.95
Pfa_spoof_asv = 1.0 - Pmiss_spoof_asv
cost_model = {"Ptar": 0.9801, "Pnon": 0.0099, "Pspoof": 0.0100,
              "Cmiss": 1, "Cfa": 10, "Cfa_spoof": 10}


def calculate_EER(labels, scores):
    """Equal Error Rate (bonafide=1, spoof=0)."""
    fpr, tpr, _ = metrics.roc_curve(labels, scores, pos_label=1)
    return brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)


def compute_tDCF(bonafide_score_cm, spoof_score_cm, Pfa_asv=Pfa_asv, Pmiss_asv=Pmiss_asv,
                 Pfa_spoof_asv=Pfa_spoof_asv, cost_model=cost_model):
    cm_scores = np.concatenate([bonafide_score_cm, spoof_score_cm])
    labels = np.concatenate([np.ones_like(bonafide_score_cm), np.zeros_like(spoof_score_cm)])
    idx = np.argsort(cm_scores)[::-1]
    sl = labels[idx]
    tar = np.sum(sl); non = len(sl) - tar
    cm_miss = np.cumsum(sl == 1) / tar
    cm_fa = np.cumsum(sl == 0) / non

    Cmiss, Cfa, Cfa_spoof = cost_model["Cmiss"], cost_model["Cfa"], cost_model["Cfa_spoof"]
    Ptar, Pnon, Pspoof = cost_model["Ptar"], cost_model["Pnon"], cost_model["Pspoof"]
    tDCF = (Cmiss * Ptar * Pmiss_asv * (1 - cm_miss)
            + Cfa * Pnon * Pfa_asv * cm_fa
            + Cfa_spoof * Pspoof * Pfa_spoof_asv * (1 - cm_miss)) / (
            Cmiss * Ptar * Pmiss_asv + Cfa * Pnon * Pfa_asv)
    return tDCF / np.min(tDCF), cm_scores[idx]


def evaluate_open_set(labels, unknown_flags, predictions, task_name, verbose=True):
    """predictions == -1 means rejected. Returns dict of rates."""
    known_mask, unknown_mask = ~unknown_flags, unknown_flags
    known_total, unknown_total = int(known_mask.sum()), int(unknown_mask.sum())

    known_accept_rate = (predictions[known_mask] != -1).mean() if known_total else np.nan
    unknown_reject_rate = (predictions[unknown_mask] == -1).mean() if unknown_total else np.nan

    known_correct = known_mask & (predictions == labels)
    known_identification = known_correct.sum() / known_total if known_total else np.nan

    accepted_known = known_mask & (predictions != -1)
    closed_set_acc = ((predictions[accepted_known] == labels[accepted_known]).mean()
                      if accepted_known.any() else np.nan)
    balanced_acc = ((known_accept_rate + unknown_reject_rate) / 2
                    if known_total and unknown_total else np.nan)

    if verbose:
        print(f"\n========== {task_name} RESULTS ==========")
        print(f"Total samples:                   {len(labels)}")
        print(f"Known samples:                   {known_total}")
        print(f"Unknown samples:                 {unknown_total}")
        print(f"Known acceptance rate:           {known_accept_rate * 100:.2f}%")
        print(f"Unknown rejection rate:          {unknown_reject_rate * 100:.2f}%")
        print(f"Known-class identification rate: {known_identification * 100:.2f}%")
        print(f"Closed-set accuracy (accepted):  {closed_set_acc * 100:.2f}%")
        print(f"Balanced open-set accuracy:      {balanced_acc * 100:.2f}%")
        print("=" * 42)

    return {"known_acceptance_rate": known_accept_rate,
            "unknown_rejection_rate": unknown_reject_rate,
            "known_identification_rate": known_identification,
            "closed_set_accuracy": closed_set_acc,
            "balanced_open_set_accuracy": balanced_acc}
