import os
import torch


def save_checkpoint(path, **payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path, model, device):
    """Loads weights into `model`, returns the full checkpoint dict."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return ckpt
