"""Evaluation script (notebook 'testing loop' cell).

Usage:
    python test.py                                   # uses config.py defaults
    python test.py --root /data/mlaad --ckpt out/best.pth
"""
import argparse

import torch

from config import SysConfig, ExpConfig
from utils import (set_seed, get_device, build_datasets, build_loaders, build_model,
                   PreEmphasis, load_checkpoint, predict_open_set, evaluate_open_set,
                   print_model_params, compute_flops)


def test(sys_cfg: SysConfig, exp_cfg: ExpConfig, device=None, with_flops=False):
    device = device or get_device()
    set_seed(exp_cfg.seed)

    train_ds, val_ds, test_ds = build_datasets(sys_cfg, exp_cfg)
    _, _, test_loader = build_loaders(train_ds, val_ds, test_ds, exp_cfg, sys_cfg.num_workers)

    pre = PreEmphasis(exp_cfg.pre_emphasis).to(device)

    # Build the model with the class counts that were saved at training time
    ckpt_raw = torch.load(sys_cfg.save_path, map_location=device, weights_only=False)
    model = build_model(exp_cfg, ckpt_raw["num_model_classes"], ckpt_raw["num_language_classes"], device)
    ckpt = load_checkpoint(sys_cfg.save_path, model, device)

    model_thr, lang_thr = float(ckpt["model_threshold"]), float(ckpt["language_threshold"])
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}")
    print(f"Model distance threshold:    {model_thr:.4f}")
    print(f"Language distance threshold: {lang_thr:.4f}")

    out = predict_open_set(model, test_loader, device, pre,
                           ckpt["model_prototypes"], model_thr,
                           ckpt["language_prototypes"], lang_thr)

    model_results = evaluate_open_set(out["m_lbl"], out["m_unk"], out["m_pred"], "SOURCE MODEL DETECTOR")
    language_results = evaluate_open_set(out["l_lbl"], out["l_unk"], out["l_pred"], "LANGUAGE DETECTOR")

    if with_flops:
        print_model_params(model)
        compute_flops(model, exp_cfg.sample_rate, device, pre, seconds=4.0)

    return model_results, language_results


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default=None)
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--flops", action="store_true", help="also print params + FLOPs (needs fvcore)")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    sys_cfg = SysConfig(root=a.root) if a.root else SysConfig()
    if a.ckpt: sys_cfg.save_path = a.ckpt
    test(sys_cfg, ExpConfig(), with_flops=a.flops)
