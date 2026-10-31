"""Central configuration (taken from the notebook's SysConfig / ExpConfig cells).

Every path / hyper-parameter lives here. train.py, test.py and dummy_testing.py
all import from this file, so you only ever edit values in ONE place.
"""
from dataclasses import dataclass, field
import os


@dataclass
class SysConfig:
    """Dataset layout (metadata-driven):

    <root>/train/*.flac   <root>/dev/*.flac   <root>/eval/*.flac
    <root>/train_metadata.csv  dev_metadata.csv  test_metadata.csv
    CSV columns: filename, model, language
    """
    root: str = "/kaggle/input/datasets/arthjshah/mlaad-source-tracing/processed_data_1"

    path_train: str = ""
    path_dev: str = ""
    path_test: str = ""
    csv_train: str = ""
    csv_dev: str = ""
    csv_test: str = ""

    save_path: str = "/kaggle/working/Waveformer.pth"
    num_workers: int = 0

    def __post_init__(self):
        # Fill anything the user did not override from `root`.
        self.path_train = self.path_train or os.path.join(self.root, "train")
        self.path_dev = self.path_dev or os.path.join(self.root, "dev")
        self.path_test = self.path_test or os.path.join(self.root, "eval")
        self.csv_train = self.csv_train or os.path.join(self.root, "train_metadata.csv")
        self.csv_dev = self.csv_dev or os.path.join(self.root, "dev_metadata.csv")
        self.csv_test = self.csv_test or os.path.join(self.root, "test_metadata.csv")


@dataclass
class ExpConfig:
    # Audio processing
    sample_rate: int = 16000
    pre_emphasis: float = 0.97
    train_duration_sec: float = 8
    test_duration_sec: float = 8

    # Model
    transformer_hidden: int = 660

    # Training
    batch_size: int = 16
    lr: float = 8e-4
    epochs: int = 15
    seed: int = 42

    # Loss / GRL
    
    lambda_: float = 1.0          # initial GRL lambda passed to the model
    max_grl_lambda: float = 0.1   # peak of the GRL schedule used in the loop

    # Prototype building: use every train batch (slow) or only N batches (fast)
    max_proto_batches: int = None  # None = full train set


def get_configs():
    return SysConfig(), ExpConfig()
