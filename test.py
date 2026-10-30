"""Evaluate a checkpoint on a manifest.   python test.py --config config/config.yaml"""
import argparse
import torch
from torch.utils.data import DataLoader

from datasets import AudioManifestDataset
from models import build_model
from utils import load_config, get_device, load_checkpoint, open_set_predict, open_set_metrics


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--manifest", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config); device = get_device(cfg["device"])

    model = build_model(cfg).to(device)
    ck = load_checkpoint(cfg["eval"]["checkpoint"], model, device); model.eval()
    d = cfg["data"]
    ds = AudioManifestDataset(args.manifest or d["test_manifest"], ck["model_to_idx"], ck["language_to_idx"],
                              d["sample_rate"], d["segment_seconds"])
    embs, ys = [], []
    for wav, y, _ in DataLoader(ds, batch_size=cfg["train"]["batch_size"], num_workers=d["num_workers"]):
        embs.append(model(wav.to(device))["embedding"].cpu()); ys.append(y)
    thr = cfg["eval"]["model_threshold"] or ck["model_threshold"]
    pred, _ = open_set_predict(torch.cat(embs), ck["model_prototypes"], thr)
    for k, v in open_set_metrics(pred, torch.cat(ys)).items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
