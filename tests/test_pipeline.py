"""End-to-end: 1 epoch of training followed by evaluation on synthetic data."""
import importlib.util
import os

from config import SysConfig, ExpConfig
from train import train

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_eval_script():
    # test.py clashes with Python's stdlib `test` package, so load it by file path.
    spec = importlib.util.spec_from_file_location("eval_script", os.path.join(ROOT, "test.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.test


def test_train_then_test(fake_root, tmp_path):
    sc = SysConfig(root=fake_root, save_path=str(tmp_path / "ckpt.pth"))
    ec = ExpConfig(train_duration_sec=1, test_duration_sec=1, transformer_hidden=32,
                   batch_size=4, epochs=1)
    hist = train(sc, ec, device="cpu")
    assert len(hist) == 1 and os.path.exists(sc.save_path)
    m_res, l_res = _load_eval_script()(sc, ec, device="cpu")
    assert 0.0 <= m_res["balanced_open_set_accuracy"] <= 1.0
