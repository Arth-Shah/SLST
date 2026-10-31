# ============================================================
# CONFIG
# ============================================================
try:
    from torchinfo import summary
    HAS_TORCHINFO = True
except Exception:
    HAS_TORCHINFO = False

save_path = r"/working/Waveformer.pth"


class SysConfig:
    """
    Metadata-based dataset structure.

    Each split contains FLAC files directly:
    
    dataset/
        train/
            *.flac
        dev/
            *.flac
        test/
            *.flac

    CSV files contain the metadata for each split.
    """

    path_train = r"train"
    path_dev   = r"dev"
    path_test  = r"eval"

    csv_train = r"train_metadata.csv"
    csv_dev   = r"dev_metadata.csv"
    csv_test  = r"test_metadata.csv"


class ExpConfig:
    # Audio processing
    sample_rate = 16000
    pre_emphasis = 0.97
    train_duration_sec = 8
    test_duration_sec = 8

    # Model
    transformer_hidden = 660

    # Training
    batch_size = 16
    lr = 8e-4
    epochs = 15

    # Training loss parametr 
    alpha = 0.1
    lambda_ = 1 


sys_cfg = SysConfig()
exp_cfg = ExpConfig()