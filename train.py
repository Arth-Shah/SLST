"""Train LI_WIN.   python train.py --config config/config.yaml"""
import argparse
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import AudioManifestDataset
from models import build_model
from utils import (load_config, set_seed, get_device, save_checkpoint, load_checkpoint,
                   open_set_predict, open_set_metrics)


@torch.no_grad()
def collect(model, loader, device):
    model.eval(); embs, ys = [], []
    for wav, y, _ in loader:
        embs.append(model(wav.to(device))["embedding"].cpu()); ys.append(y)
    return torch.cat(embs), torch.cat(ys)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config.yaml")
    cfg = load_config(ap.parse_args().config)
    set_seed(cfg["seed"]); device = get_device(cfg["device"])
    d, t = cfg["data"], cfg["train"]

    # label maps are built from the training manifest (sorted -> stable indices)
    df = pd.read_csv(d["train_manifest"])
    m2i = {k: i for i, k in enumerate(sorted(df["model"].unique()))}
    l2i = {k: i for i, k in enumerate(sorted(df["language"].unique()))}
    cfg["model"]["num_model_classes"], cfg["model"]["num_language_classes"] = len(m2i), len(l2i)

    mk = lambda p, tr: DataLoader(AudioManifestDataset(p, m2i, l2i, d["sample_rate"], d["segment_seconds"], tr),
                                  batch_size=t["batch_size"], shuffle=tr, num_workers=d["num_workers"])
    train_dl, val_dl = mk(d["train_manifest"], True), mk(d["val_manifest"], False)

    model = build_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"], betas=tuple(t["betas"]), weight_decay=t["weight_decay"])
    start = 0
    if t["resume"]:
        ck = load_checkpoint(t["resume"], model, device)
        opt.load_state_dict(ck["optimizer_state_dict"]); start = ck["epoch"] + 1

    for epoch in range(start, t["epochs"]):
        model.train(); run = 0.0
        for wav, y, l in tqdm(train_dl, desc=f"epoch {epoch}"):
            wav, y, l = wav.to(device), y.to(device), l.to(device)
            out = model(wav, grl_lambda=t["grl_lambda"])
            loss = F.cross_entropy(out["model_logits"], y) + \
                   t["language_loss_weight"] * F.cross_entropy(out["language_logits"], l)
            opt.zero_grad(); loss.backward(); opt.step(); run += loss.item()
        print(f"epoch {epoch}  train_loss={run / len(train_dl):.4f}")

        # prototypes = mean embedding per class (train set), then validate open-set
        emb, y = collect(model, DataLoader(train_dl.dataset, batch_size=t["batch_size"]), device)
        protos = torch.stack([emb[y == c].mean(0) for c in range(len(m2i))])
        vemb, vy = collect(model, val_dl, device)
        thr = cfg["eval"]["model_threshold"] or 0.5   # TODO: calibrate (e.g. on val unknowns)
        pred, _ = open_set_predict(vemb, protos, thr)
        metrics = open_set_metrics(pred, vy); print(metrics)

        save_checkpoint(f"{t['save_dir']}/epoch_{epoch}.pth", model, opt, epoch, {
            "num_model_classes": len(m2i), "num_language_classes": len(l2i),
            "model_to_idx": m2i, "language_to_idx": l2i, "model_prototypes": protos,
            "model_threshold": thr, "grl_lambda": t["grl_lambda"],
            **{f"dev_model_{k}": v for k, v in metrics.items()}})


if __name__ == "__main__":
    main()
