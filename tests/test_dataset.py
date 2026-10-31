import os
import torch
from audio_dataset import AudioMetadataDataset

SR, DUR = 16000, 1.0


def _ds(root, split, csv, **kw):
    return AudioMetadataDataset(os.path.join(root, split), os.path.join(root, csv),
                                sample_rate=SR, duration_sec=DUR, **kw)


def test_train_creates_mappings(fake_root):
    ds = _ds(fake_root, "train", "train_metadata.csv")
    assert len(ds.model_to_idx) == 3 and len(ds.language_to_idx) == 2
    assert ds.UNKNOWN_MODEL == 3 and ds.UNKNOWN_LANGUAGE == 2


def test_item_shapes_and_dtypes(fake_root):
    wav, m, l, mu, lu = _ds(fake_root, "train", "train_metadata.csv")[0]
    assert wav.shape == (int(SR * DUR),) and wav.dtype == torch.float32
    assert m.dtype == l.dtype == mu.dtype == lu.dtype == torch.long


def test_all_items_load_with_fixed_length(fake_root):       # pad / crop / resample / stereo
    ds = _ds(fake_root, "train", "train_metadata.csv")
    assert all(ds[i][0].shape[0] == SR for i in range(len(ds)))


def test_unknown_flags_on_dev(fake_root):
    tr = _ds(fake_root, "train", "train_metadata.csv")
    dv = _ds(fake_root, "dev", "dev_metadata.csv", model_to_idx=tr.model_to_idx,
             language_to_idx=tr.language_to_idx, random_crop=False)
    flags_m = [int(dv[i][3]) for i in range(len(dv))]
    flags_l = [int(dv[i][4]) for i in range(len(dv))]
    assert sum(flags_m) == 3 and sum(flags_l) == 3
    unk_item = next(dv[i] for i in range(len(dv)) if dv[i][3] == 1)
    assert int(unk_item[1]) == dv.UNKNOWN_MODEL


def test_eval_crop_is_deterministic(fake_root):
    tr = _ds(fake_root, "train", "train_metadata.csv")
    dv = _ds(fake_root, "dev", "dev_metadata.csv", model_to_idx=tr.model_to_idx,
             language_to_idx=tr.language_to_idx, random_crop=False)
    assert torch.equal(dv[0][0], dv[0][0])
