"""Print metadata and parameter counts stored in a LI_WIN checkpoint."""
import argparse
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="checkpoints/LI_WIN.pth")
a = ap.parse_args()
c = torch.load(a.ckpt, map_location="cpu", weights_only=False)
for k, v in c.items():
    if k in ("model_state_dict", "optimizer_state_dict"):
        continue
    print(f"{k}: {v.shape if hasattr(v, 'shape') else v}")
sd = c["model_state_dict"]
print(f"\n{len(sd)} tensors, {sum(t.numel() for t in sd.values()):,} parameters")
