"""Checkpoint format (matches LI_WIN.pth):
epoch, model_state_dict, optimizer_state_dict, num_model_classes, num_language_classes,
model_to_idx, language_to_idx, model_threshold, language_threshold,
model_prototypes (24,64), language_prototypes (8,64), val_* / dev_* metrics, grl_lambda.
"""
import torch


def save_checkpoint(path, model, optimizer, epoch, extra):
    torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict() if optimizer else None, **extra}, path)


def load_checkpoint(path, model=None, device="cpu", strict=True):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if model is not None:
        model.load_state_dict(ckpt["model_state_dict"], strict=strict)
    return ckpt
