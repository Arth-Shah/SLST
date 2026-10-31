"""Parameter count + FLOPs (notebook 'Flops calculations' cells). fvcore is optional."""
import torch


def print_model_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    print("=" * 60)
    print("MODEL PARAMETER SUMMARY")
    print("=" * 60)
    print(f"{'Trainable params':<25}: {trainable:,}")
    print(f"{'Total params':<25}: {total:,}")
    print(f"{'Model size (MiB)':<25}: {size_mb:.2f}")
    print("=" * 60)
    return trainable, total, size_mb


def compute_flops(model, sample_rate, device, pre=None, seconds=4.0):
    """Returns (MACs, FLOPs, GFLOPs per second of audio) or None if fvcore is missing."""
    try:
        from fvcore.nn import FlopCountAnalysis
    except ImportError:
        print("fvcore not installed -> `pip install fvcore` to get FLOPs. Skipping.")
        return None
    was_training = model.training
    model.eval()
    wav = torch.randn(1, int(sample_rate * seconds), device=device)
    if pre is not None:
        wav = pre(wav)
    macs = FlopCountAnalysis(model, wav).total()
    flops = macs * 2
    print(f"Input {list(wav.shape)} | MACs {macs/1e9:.3f} G | FLOPs {flops/1e9:.3f} G "
          f"| {flops/1e9/seconds:.3f} GFLOPs per sec audio")
    model.train(was_training)
    return macs, flops, flops / 1e9 / seconds
