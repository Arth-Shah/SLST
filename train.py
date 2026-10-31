"""Training script (all logic taken from the notebook training-loop cell).

Usage:
    python train.py                              # uses config.py defaults
    python train.py --root /data/mlaad --epochs 10 --save_path out/best.pth
"""
import argparse
import math

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from config import SysConfig, ExpConfig
from utils import (set_seed, get_device, grl_lambda_schedule, build_datasets, build_loaders,
                   build_model, PreEmphasis, collect_embeddings, build_prototypes,
                   minimum_cosine_distance, select_threshold, save_checkpoint,
                   print_model_params)


def train(sys_cfg: SysConfig, exp_cfg: ExpConfig, device=None):
    device = device or get_device()
    set_seed(exp_cfg.seed)

    # ---------- data ----------
    train_ds, val_ds, test_ds = build_datasets(sys_cfg, exp_cfg)
    train_loader, val_loader, _ = build_loaders(train_ds, val_ds, test_ds, exp_cfg,
                                                sys_cfg.num_workers)
    NUM_MODEL_CLASSES = len(train_ds.model_to_idx)
    NUM_LANGUAGE_CLASSES = len(train_ds.language_to_idx)

    # ---------- model ----------
    pre = PreEmphasis(exp_cfg.pre_emphasis).to(device)
    model = build_model(exp_cfg, NUM_MODEL_CLASSES, NUM_LANGUAGE_CLASSES, device)
    opt = torch.optim.Adam(model.parameters(), lr=exp_cfg.lr)
    criterion_model = nn.CrossEntropyLoss()
    criterion_language = nn.CrossEntropyLoss()
    print_model_params(model)

    best_score = -float("inf")
    history = []

    for epoch in range(1, exp_cfg.epochs + 1):
        model.grl.lambda_ = grl_lambda_schedule(epoch, exp_cfg.epochs, exp_cfg.max_grl_lambda)
        print(f"\nEpoch {epoch}/{exp_cfg.epochs} | GRL lambda: {model.grl.lambda_:.4f}")

        # ==================== TRAIN ====================
        model.train()
        tot_loss = tot_ml = tot_ll = 0.0
        n_m = n_l = c_m = c_l = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]", leave=False)
        for wav, m_lbl, l_lbl, m_unk, l_unk in pbar:
            wav = pre(wav.to(device))
            m_lbl, l_lbl = m_lbl.to(device), l_lbl.to(device)
            m_mask, l_mask = ~m_unk.to(device).bool(), ~l_unk.to(device).bool()

            opt.zero_grad(set_to_none=True)
            m_logits, l_logits = model(wav)

            loss_m = (criterion_model(m_logits[m_mask], m_lbl[m_mask])
                      if m_mask.any() else m_logits.sum() * 0.0)
            loss_l = (criterion_language(l_logits[l_mask], l_lbl[l_mask])
                      if l_mask.any() else l_logits.sum() * 0.0)

            # GRL flips the language gradient only inside the shared front-end
            loss = loss_m + loss_l
            loss.backward()
            opt.step()

            nm, nl = int(m_mask.sum()), int(l_mask.sum())
            n_m += nm; n_l += nl
            tot_ml += loss_m.item() * nm; tot_ll += loss_l.item() * nl
            tot_loss += loss.item() * wav.size(0)
            if nm: c_m += (m_logits[m_mask].argmax(1) == m_lbl[m_mask]).sum().item()
            if nl: c_l += (l_logits[l_mask].argmax(1) == l_lbl[l_mask]).sum().item()
            pbar.set_postfix(model_acc=f"{100*c_m/max(n_m,1):.1f}%",
                             lang_acc=f"{100*c_l/max(n_l,1):.1f}%")

        tr_ml, tr_ll = tot_ml / max(n_m, 1), tot_ll / max(n_l, 1)
        tr_ma, tr_la = c_m / max(n_m, 1), c_l / max(n_l, 1)

        # ==================== VALIDATION (closed-set part) ====================
        model.eval()
        v_ml = v_ll = 0.0
        vn_m = vn_l = vc_m = vc_l = 0
        with torch.no_grad():
            for wav, m_lbl, l_lbl, m_unk, l_unk in tqdm(val_loader, desc=f"Epoch {epoch} [Val]", leave=False):
                wav = pre(wav.to(device))
                m_lbl, l_lbl = m_lbl.to(device), l_lbl.to(device)
                m_mask, l_mask = ~m_unk.to(device).bool(), ~l_unk.to(device).bool()
                m_logits, l_logits = model(wav)
                if m_mask.any():
                    n = int(m_mask.sum())
                    v_ml += criterion_model(m_logits[m_mask], m_lbl[m_mask]).item() * n
                    vn_m += n
                    vc_m += (m_logits[m_mask].argmax(1) == m_lbl[m_mask]).sum().item()
                if l_mask.any():
                    n = int(l_mask.sum())
                    v_ll += criterion_language(l_logits[l_mask], l_lbl[l_mask]).item() * n
                    vn_l += n
                    vc_l += (l_logits[l_mask].argmax(1) == l_lbl[l_mask]).sum().item()
        v_ml, v_ll = v_ml / max(vn_m, 1), v_ll / max(vn_l, 1)
        v_ma, v_la = vc_m / max(vn_m, 1), vc_l / max(vn_l, 1)

        # ==================== PROTOTYPES + OPEN-SET THRESHOLDS ====================
        tr_me, tr_ml_, tr_mu, tr_le, tr_ll_, tr_lu = collect_embeddings(
            model, train_loader, device, pre, f"Epoch {epoch} [Train Emb]",
            max_batches=exp_cfg.max_proto_batches)
        model_protos = build_prototypes(tr_me, tr_ml_, tr_mu, NUM_MODEL_CLASSES)
        lang_protos = build_prototypes(tr_le, tr_ll_, tr_lu, NUM_LANGUAGE_CLASSES)

        d_me, d_ml, d_mu, d_le, d_ll, d_lu = collect_embeddings(
            model, val_loader, device, pre, f"Epoch {epoch} [Dev Emb]")
        m_dist, m_near = minimum_cosine_distance(d_me, model_protos)
        l_dist, l_near = minimum_cosine_distance(d_le, lang_protos)

        thr_m, bal_m = select_threshold(m_dist, d_mu)
        thr_l, bal_l = select_threshold(l_dist, d_lu)

        m_known, m_unseen = ~d_mu, d_mu
        m_acc = m_dist <= thr_m
        known_cnt, unk_cnt = int(m_known.sum()), int(m_unseen.sum())
        known_ident = (((m_near == d_ml) & m_acc & m_known).sum().item() / known_cnt
                       if known_cnt else float("nan"))
        unk_reject = ((~m_acc[m_unseen]).float().mean().item() if unk_cnt else float("nan"))
        score = (0.5 * (known_ident + unk_reject) if known_cnt and unk_cnt else float("nan"))

        print(f"\nEpoch {epoch} Summary")
        print(f"  Train  model loss {tr_ml:.4f} acc {tr_ma*100:.2f}% | lang loss {tr_ll:.4f} acc {tr_la*100:.2f}%")
        print(f"  Dev    model loss {v_ml:.4f} acc {v_ma*100:.2f}% | lang loss {v_ll:.4f} acc {v_la*100:.2f}%")
        print(f"  Thresholds: model {thr_m:.4f} | language {thr_l:.4f}")
        print(f"  Balanced open-set acc: model {bal_m*100:.2f}% | language {bal_l*100:.2f}%")
        print(f"  Known-model identification {known_ident*100:.2f}% | unknown rejection {unk_reject*100:.2f}%")
        print(f"  Combined model open-set score {score*100:.2f}%")

        # If DEV has no unknown classes the open-set score is NaN -> fall back to closed-set acc
        select_metric = score if not math.isnan(score) else v_ma
        history.append({"epoch": epoch, "train_model_acc": tr_ma, "train_lang_acc": tr_la,
                        "val_model_acc": v_ma, "val_lang_acc": v_la, "score": score})

        if select_metric > best_score:
            best_score = select_metric
            save_checkpoint(
                sys_cfg.save_path,
                epoch=epoch,
                model_state_dict=model.state_dict(),
                optimizer_state_dict=opt.state_dict(),
                num_model_classes=NUM_MODEL_CLASSES,
                num_language_classes=NUM_LANGUAGE_CLASSES,
                model_to_idx=train_ds.model_to_idx,
                language_to_idx=train_ds.language_to_idx,
                model_threshold=thr_m,
                language_threshold=thr_l,
                model_prototypes=model_protos,
                language_prototypes=lang_protos,
                val_model_loss=v_ml, val_language_loss=v_ll,
                dev_model_balanced_open_set_acc=bal_m,
                dev_language_balanced_open_set_acc=bal_l,
                dev_model_known_identification=known_ident,
                dev_model_unknown_rejection=unk_reject,
                dev_model_open_set_score=score,
                grl_lambda=model.grl.lambda_,
            )
            print(f"  >> Saved best checkpoint -> {sys_cfg.save_path} (metric {best_score*100:.2f}%)")
        print("-" * 75)

    return history


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default=None, help="dataset root (overrides config.py)")
    p.add_argument("--save_path", type=str, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    sys_cfg = SysConfig(root=a.root) if a.root else SysConfig()
    exp_cfg = ExpConfig()
    if a.save_path: sys_cfg.save_path = a.save_path
    if a.epochs: exp_cfg.epochs = a.epochs
    if a.batch_size: exp_cfg.batch_size = a.batch_size
    if a.lr: exp_cfg.lr = a.lr
    train(sys_cfg, exp_cfg)
