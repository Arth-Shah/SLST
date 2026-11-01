# LIST: Language-Independent Open-Set Source Tracing of Synthetic Speech

A PyTorch implementation of a raw-waveform **Rawformer** with **Wavelet base network** that identifies *which TTS / voice-generation model* produced an audio clip, while staying **independent of the spoken language**.

Two classifier share one front-end:

- a **source-model classifier** that learns to recognise the generator, and
- a **language classifier** connected through a **Gradient Reversal Layer (GRL)**, which pushes the shared features to carry *no* language information.

Evaluation is **open-set**: samples from generators or languages never seen in training must be *rejected as unknown*, not forced into a known class.

---

## Table of contents

- [Method overview](#method-overview)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Model Complexity](#model-complexity)
- [Dataset format](#dataset-format)
- [Quick start](#quick-start)
- [Training](#training)
- [Evaluation](#evaluation)
- [Configuration](#configuration)
- [Testing](#testing)
- [Notebooks and pretrained checkpoints](#notebooks-and-pretrained-checkpoints)
- [How open-set decisions work](#how-open-set-decisions-work)
- [Troubleshooting](#troubleshooting)
- [License](#license)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [Contact](#contact)

---

## Method overview

```
raw waveform (B, T)
   │  PreEmphasis (0.97)
   ▼
Frontend_S  : SincConv (70 mel-spaced band-pass filters) → |·| → max-pool → BN + SELU
              → 4 × Conv2DBlock_S                                  → [B, 64, f, t]
   ▼
PositionalAggregator1D : flatten f·t, add sinusoidal encoding      → [B, f·t, 64]
   ├───────────────────────────────┐
   ▼                               ▼  GradientReversal (λ)
Model classifier                 Language classifier
(2 × Wavelet base encoder         (2 × Wavelet base encoder
 + SequencePooling + FC)          + SequencePooling + FC)
   ▼                               ▼
source-model logits / embedding   language logits / embedding
```

- **Wavelet base network** replaces softmax attention with a gated bump-wavelet feature map per head.
- **GRL** is applied only on the language branch, so the language classifier trains normally while the shared front-end receives the *reversed* language gradient. The GRL strength λ follows a DANN-style ramp from 0 to `max_grl_lambda` over the epochs.
- **Open-set inference** uses cosine distance to per-class prototypes plus a threshold picked on the dev set.

---

## Repository structure

```
.
├── audio_dataset.py        # Metadata-driven dataset with UNKNOWN labels for open-set
├── config.py               # SysConfig (paths) and ExpConfig (hyper-parameters)
├── train.py                # Training + prototype / threshold selection + checkpointing
├── test.py                 # Open-set evaluation of a saved checkpoint
├── dummy_testing.py        # One-command smoke test on synthetic data
├── requirements.txt
├── LICENSE
│
├── models/                 # Network code
│   ├── classifier.py       #   Rawformer_S (full model), RawformerClassifierWavelet
│   ├── fronted.py          #   SincConv, Conv2DBlock_S, Frontend_S
│   ├── positional_encoding.py
│   ├── win_tranformer_encoder.py   # Wavelet base transformer encoder layer
│   ├── pooling.py          #   SequencePooling
│   ├── grl.py              #   Gradient Reversal Layer
│   └── imports.py          #   shared imports
│
├── utils/                  # Helpers shared by train / test
│   ├── preprocessing.py    #   PreEmphasis
│   ├── open_set.py         #   embeddings, prototypes, distances, threshold, prediction
│   ├── metrics.py          #   EER, t-DCF, open-set metrics
│   ├── checkpoint.py       #   save / load checkpoints
│   ├── model_stats.py      #   parameter count and FLOPs
│   └── common.py           #   seeding, GRL schedule, dataset / loader / model builders
│
├── tests/                  # pytest suite (models, utils, dataset, end-to-end)
│
├── datasets/               # Put / link your data here (not tracked)
│
└── notebooks/
    ├── experiments/
    │   ├── notebooks/      #   win, language-dependent-WIN, language-independent-WIN
    │   └── models/         #   WIN.pth, LD_WIN.pth, LI_WIN.pth
    └── ablations/
        ├── notebooks/      #   WIN_LD_softmax, WIN_LI_softmax
        └── models/         #   corresponding model code (zip)
```

---

## Installation

Python 3.9+ is recommended.

```bash
git clone <your-repo-url>
cd <your-repo-name>
pip install -r requirements.txt
```

`fvcore` is optional and only needed to report FLOPs (`python test.py --flops`).

A GPU is optional. The code uses CUDA automatically when available.

---
## Model Complexity

### Option 1: During testing

Add the `--flops` flag when evaluating. After the test results, it also prints the model complexity:

```bash
python test.py --root /path/to/dataset_root --ckpt outputs/best.pth --flops
```

This reports trainable parameters, total parameters, model size (MiB), MACs, FLOPs and GFLOPs per second of audio. FLOPs are measured on 4 s of 16 kHz audio, with FLOPs = 2 × MACs. It needs `pip install fvcore`.

### Option 2: Without data or a checkpoint

To check only the parameter count, run this from the repository root. Replace `24` and `8` with your number of source models and languages:

```bash
python -c "from config import ExpConfig; from utils import build_model, print_model_params; print_model_params(build_model(ExpConfig(), 24, 8, 'cpu'))"
```

This reports trainable parameters, total parameters and model size (MiB).

### Option 3: Layer-wise breakdown

For a layer-by-layer table, install `torchinfo` (`pip install torchinfo`) and run:

```bash
python -c "import torch; from config import ExpConfig; from utils import build_model; from torchinfo import summary; m = build_model(ExpConfig(), 24, 8, 'cpu'); summary(m, input_data=torch.randn(1, 64000), depth=4, col_names=['output_size','num_params'])"
```

## Dataset format

The code expects the MLAAD source-tracing layout (any dataset with the same layout works):

```
<root>/
├── train/   *.flac
├── dev/     *.flac
├── eval/    *.flac
├── train_metadata.csv
├── dev_metadata.csv
└── test_metadata.csv
```

Each CSV has three columns:

| column | meaning |
|---|---|
| `filename` | audio file name inside the split folder |
| `model` | name of the generator that produced the clip |
| `language` | language of the clip |

Label handling:

- **Train** defines the known label maps (`model_to_idx`, `language_to_idx`).
- **Dev / eval** reuse those maps. Any label not seen in training becomes `UNKNOWN_MODEL` / `UNKNOWN_LANGUAGE` and is flagged with `*_is_unknown = 1`.
- Audio is converted to mono, resampled to 16 kHz, then randomly cropped (train) or cropped from the start (dev/test) or zero-padded to a fixed duration.

---

## Quick start

Verify the installation with no real data:

```bash
python dummy_testing.py
```

It generates a tiny synthetic open-set dataset, then checks the models, dataset, utilities, training and evaluation, printing PASS / FAIL for each step. Expected last line: `15/15 checks passed`.

---

## Training

```bash
python train.py --root /path/to/dataset_root --save_path outputs/best.pth
```

Optional arguments: `--epochs`, `--batch_size`, `--lr`.

Each epoch the script:

1. trains both classifiers (loss = model CE + language CE, with the GRL on the language branch),
2. validates on the dev set,
3. builds class prototypes from training embeddings,
4. selects distance thresholds on the dev set,
5. saves a checkpoint when the combined open-set score improves.

The checkpoint contains the weights, label maps, prototypes, thresholds and dev metrics.

---

## Evaluation

```bash
python test.py --root /path/to/dataset_root --ckpt outputs/best.pth
```

Add `--flops` to print parameter count and FLOPs.

Reported for both the source-model and language detectors:

- known acceptance rate
- unknown rejection rate
- known-class identification rate
- closed-set accuracy (on accepted samples)
- balanced open-set accuracy

`utils/metrics.py` also provides `calculate_EER` and `compute_tDCF` for countermeasure-style scoring.

---

## Configuration

All settings live in `config.py`.

| Setting | Default | Description |
|---|---|---|
| `root` | dataset path | dataset root; split folders and CSVs are derived from it |
| `save_path` | `/Waveformer.pth` | where the best checkpoint is written |
| `sample_rate` | 16000 | audio sample rate |
| `pre_emphasis` | 0.97 | pre-emphasis coefficient |
| `train_duration_sec` / `test_duration_sec` | 8 / 8 | clip length |
| `transformer_hidden` | 660 | FFN hidden size in encoder layers |
| `batch_size` | 16 | batch size |
| `lr` | 8e-4 | Adam learning rate |
| `epochs` | 15 | training epochs |
| `max_grl_lambda` | 0.1 | peak of the GRL schedule |
| `max_proto_batches` | `None` | limit batches used to build prototypes (faster epochs) |

---

## Testing

```bash
python dummy_testing.py        # end-to-end smoke test
python -m pytest tests -q      # unit and integration tests
```

Note: `test.py` is an evaluation script, not a pytest file, and its name matches Python's standard `test` package. Run it directly with `python test.py` rather than importing it.

---

## Notebooks and pretrained checkpoints

| Path | Content |
|---|---|
| `notebooks/experiments/notebooks/win.ipynb` | baseline WIN experiment |
| `notebooks/experiments/notebooks/language-dependent-WIN.ipynb` | language-dependent variant |
| `notebooks/experiments/notebooks/language-independent-WIN.ipynb` | language-independent variant (GRL) |
| `notebooks/experiments/models/*.pth` | `WIN.pth`, `LD_WIN.pth`, `LI_WIN.pth` checkpoints |
| `notebooks/ablations/` | softmax-attention ablations (`WIN_LD_softmax`, `WIN_LI_softmax`) |

The notebooks are the original experiments. `train.py` / `test.py` reproduce the language-independent pipeline as scripts.

---

## How open-set decisions work

1. Embeddings from the model (and language) branch are L2-normalised.
2. One **prototype** per known class is the normalised mean of its training embeddings.
3. A sample's score is the minimum cosine distance (`1 − cosine similarity`) to any prototype.
4. A **threshold** is chosen on the dev set to maximise balanced accuracy between accepting known samples and rejecting unknown ones.
5. At test time, a sample is assigned the nearest class if its distance is at or below the threshold, otherwise it is **rejected as unknown** (`-1`).

---

## Troubleshooting

- **`ModuleNotFoundError`**: run commands from the repository root.
- **Out of memory**: lower `--batch_size` or set `train_duration_sec` to 4.
- **Slow epochs**: set `max_proto_batches` (for example 50) in `config.py`.
- **`FileNotFoundError` for audio**: check that CSV `filename` values match files in the split folder.
- **Dev set has no unknown classes**: the threshold falls back to the 95th percentile of known distances, and checkpoint selection uses closed-set accuracy.

---

## License

See [LICENSE](LICENSE).

## Citation

If you use this work in your research, please cite:

```
@article{LIST,
  author={Shah, Arth J. and Ladva, Bhargav R. and Patil, Hemant A.},
  journal={Submitted to IEEE Signal Processing Letters}, 
  title={Lost in Language or Led to the Source?}, 
  year={2026},
  volume={xx},
  number={xx},
  pages={xx},
  keywords={xxx},
  doi={xxx}
}
```
---
## Acknowledgements

This repository is built on top of several open source projects. 
- [WIN repo](https://github.com/Arth-Shah/WIN)
- [AASIST repo](https://github.com/clovaai/aasist)
- [Rawformer Repo](https://github.com/rst0070/Rawformer-implementation-anti-spoofing)

---

## Contact

Authors:
Arth J. Shah
Bhargav R. Ladva
Hemant A. Patil

Email:
[202521004@dau.ac.in](mailto:202521004@dau.ac.in),
[arth123shah@gmail.com](mailto:arth123shah@gmail.com),
[bhargavladva453@gmail.com](mailto:bhargavladva453@gmail.com) 
