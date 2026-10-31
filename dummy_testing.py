"""One-command smoke test: `python dummy_testing.py`

Builds a tiny synthetic open-set dataset (flac + CSV) in a temp folder and checks every
piece of the project in order: models -> dataset -> utils -> train.py -> test.py.
Prints PASS/FAIL per check and exits with code 1 if anything fails.
No real data, no GPU required (uses CPU unless CUDA is available).
"""
import importlib.util
import os
import sys
import tempfile
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

RESULTS = []


def check(name):
    def deco(fn):
        def run(*a, **k):
            t0 = time.time()
            try:
                fn(*a, **k)
                RESULTS.append((name, True, time.time() - t0, ""))
                print(f"  [PASS] {name} ({time.time() - t0:.1f}s)")
            except Exception as e:                      # noqa: BLE001
                RESULTS.append((name, False, time.time() - t0, repr(e)))
                print(f"  [FAIL] {name}: {e!r}")
                traceback.print_exc(limit=3)
        return run
    return deco


DEVICE = "cpu"
STATE = {}


# ------------------------------------------------------------------ 1. models
@check("imports (models / utils / dataset / config)")
def t_imports():
    import models, utils, audio_dataset, config  # noqa: F401


@check("PreEmphasis keeps (B,T) shape")
def t_pre():
    from utils import PreEmphasis
    x = torch.randn(2, 16000)
    assert PreEmphasis(0.97)(x).shape == x.shape


@check("Frontend_S -> [B,64,f,t]")
def t_front():
    from models import Frontend_S
    out = Frontend_S(device=DEVICE)(torch.randn(2, 32000))
    assert out.ndim == 4 and out.shape[1] == 64, out.shape


@check("PositionalAggregator1D -> [B,f*t,C] (and grows for long input)")
def t_pos():
    from models import PositionalAggregator1D
    pa = PositionalAggregator1D(64, 23 * 16, DEVICE)
    assert pa(torch.randn(2, 64, 5, 7)).shape == (2, 35, 64)
    assert pa(torch.randn(1, 64, 30, 30)).shape == (1, 900, 64)


@check("Rawformer_S forward (logits + embeddings) at 2s and 8s audio")
def t_model():
    from models import Rawformer_S
    m = Rawformer_S(DEVICE, transformer_hidden=32, num_model_classes=5, num_language_classes=3)
    for sec in (2, 8):
        ml, ll = m(torch.randn(2, 16000 * sec))
        assert ml.shape == (2, 5) and ll.shape == (2, 3)
    me, ml, le, ll = m(torch.randn(2, 32000), return_embedding=True)
    assert me.shape == (2, 64) and le.shape == (2, 64)


@check("GRL: identity forward, gradient * -lambda backward")
def t_grl():
    from models import GradientReversal
    x = torch.ones(3, requires_grad=True)
    y = GradientReversal(0.5)(x)
    assert torch.equal(y, x)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))


@check("Backward pass works: gradients reach the shared front-end")
def t_backward():
    from models import Rawformer_S
    m = Rawformer_S(DEVICE, transformer_hidden=32, num_model_classes=3, num_language_classes=2)
    ml, ll = m(torch.randn(2, 16000))
    (ml.sum() + ll.sum()).backward()
    g = m.front_end.conv_blocks[0].layers[0].weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0


# ------------------------------------------------------------------ 2. data
@check("make synthetic dataset (flac + CSV, mixed sr / stereo / lengths)")
def t_fake():
    from tests.fake_data import make_fake_dataset
    STATE["root"] = make_fake_dataset(STATE["tmp"])
    assert os.path.exists(os.path.join(STATE["root"], "train_metadata.csv"))


@check("AudioMetadataDataset: shapes, label maps, UNKNOWN flags on dev")
def t_dataset():
    from config import SysConfig, ExpConfig
    from utils import build_datasets
    sc = SysConfig(root=STATE["root"])
    ec = ExpConfig(train_duration_sec=1, test_duration_sec=1)
    tr, dv, te = build_datasets(sc, ec)
    STATE["ec"], STATE["sc"] = ec, sc
    assert len(tr.model_to_idx) == 3 and len(tr.language_to_idx) == 2
    wav, m, l, mu, lu = tr[0]
    assert wav.shape == (16000,)
    assert sum(int(dv[i][3]) for i in range(len(dv))) == 3     # unseen models
    assert sum(int(dv[i][4]) for i in range(len(dv))) == 3     # unseen languages
    assert torch.equal(dv[0][0], dv[0][0])                     # deterministic eval crop


@check("DataLoader yields 5-tuple batches")
def t_loader():
    from utils import build_datasets, build_loaders
    tr, dv, te = build_datasets(STATE["sc"], STATE["ec"])
    STATE["ec"].batch_size = 4
    trl, _, _ = build_loaders(tr, dv, te, STATE["ec"])
    batch = next(iter(trl))
    assert len(batch) == 5 and batch[0].shape == (4, 16000)


# ------------------------------------------------------------------ 3. utils
@check("open-set utils: prototypes / distance / threshold")
def t_openset():
    from utils import build_prototypes, minimum_cosine_distance, select_threshold
    emb = F.normalize(torch.randn(20, 8), dim=1)
    protos = build_prototypes(emb, torch.arange(20) % 4, torch.zeros(20, dtype=torch.bool), 4)
    d, n = minimum_cosine_distance(protos.clone(), protos)
    assert torch.allclose(d, torch.zeros(4), atol=1e-5)
    t, s = select_threshold(torch.tensor([.1, .2, .8, .9]), torch.tensor([0, 0, 1, 1]).bool())
    assert .2 < t < .8 and s == 1.0


@check("metrics: EER / t-DCF / evaluate_open_set")
def t_metrics():
    from utils import calculate_EER, compute_tDCF, evaluate_open_set
    rng = np.random.default_rng(0)
    b, s = rng.normal(2, 1, 200), rng.normal(-2, 1, 200)
    assert calculate_EER(np.r_[np.ones(200), np.zeros(200)], np.r_[b, s]) < 0.1
    assert abs(compute_tDCF(b, s)[0].min() - 1) < 1e-9
    r = evaluate_open_set(np.array([0, 1, 3]), np.array([0, 0, 1], bool), np.array([0, 1, -1]), "x", False)
    assert r["balanced_open_set_accuracy"] == 1.0


@check("model_stats: parameter count (+ FLOPs if fvcore installed)")
def t_stats():
    from models import Rawformer_S
    from utils import print_model_params, compute_flops, PreEmphasis
    m = Rawformer_S(DEVICE, transformer_hidden=32, num_model_classes=3, num_language_classes=2)
    assert print_model_params(m)[1] > 0
    compute_flops(m, 16000, DEVICE, PreEmphasis(), seconds=1.0)   # prints a notice if fvcore missing


# ------------------------------------------------------------------ 4. train / test
@check("train.py: 2 epochs, checkpoint saved with all keys")
def t_train():
    from config import SysConfig, ExpConfig
    from train import train
    ck = os.path.join(STATE["tmp"], "ckpt", "best.pth")
    sc = SysConfig(root=STATE["root"], save_path=ck)
    ec = ExpConfig(train_duration_sec=1, test_duration_sec=1, transformer_hidden=32,
                   batch_size=4, epochs=2)
    hist = train(sc, ec, device=DEVICE)
    assert len(hist) == 2 and os.path.exists(ck)
    c = torch.load(ck, map_location="cpu", weights_only=False)
    for k in ["model_state_dict", "model_prototypes", "language_prototypes", "model_threshold",
              "language_threshold", "model_to_idx", "language_to_idx", "num_model_classes"]:
        assert k in c, f"missing {k}"
    assert c["model_prototypes"].shape == (3, 64) and c["language_prototypes"].shape == (2, 64)
    STATE.update(sc=sc, ec=ec)


@check("test.py: loads checkpoint, evaluates both detectors")
def t_test():
    spec = importlib.util.spec_from_file_location("eval_script", os.path.join(ROOT, "test.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    m_res, l_res = mod.test(STATE["sc"], STATE["ec"], device=DEVICE)
    for r in (m_res, l_res):
        assert 0.0 <= r["balanced_open_set_accuracy"] <= 1.0


def main():
    print(f"\nDummy test  |  device={DEVICE}  |  torch {torch.__version__}\n" + "=" * 60)
    with tempfile.TemporaryDirectory() as tmp:
        STATE["tmp"] = tmp
        for fn in [t_imports, t_pre, t_front, t_pos, t_model, t_grl, t_backward,
                   t_fake, t_dataset, t_loader, t_openset, t_metrics, t_stats, t_train, t_test]:
            fn()
    ok = sum(r[1] for r in RESULTS)
    print("=" * 60 + f"\n{ok}/{len(RESULTS)} checks passed")
    for n, p, _, err in RESULTS:
        if not p:
            print(f"  FAILED: {n}\n     {err}")
    sys.exit(0 if ok == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
