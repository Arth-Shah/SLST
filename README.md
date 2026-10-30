# LI_WIN – Language-Independent TTS Source Attribution (Open-Set)

Identifies **which text-to-speech system** produced a synthetic utterance, while an adversarial
language branch (gradient-reversal layer) pushes the features to be **language-independent**.
Unknown generators are rejected by thresholding cosine similarity to learned class prototypes.

## Model (read from `checkpoints/LI_WIN.pth`)
| Part | Details |
|---|---|
| Front-end | Sinc band-pass bank (70 filters × 129 taps) → BN → 4 conv blocks (32, 32, 64, 64 ch) |
| Tokens | 64-d, learned positional embedding for up to 736 positions |
| Branch 1 | 2 transformer encoders (8 gated heads, FFN 660) + SeqPool → **24 TTS systems** |
| Branch 2 | Same transformer, behind a GRL (λ≈0.1) → **8 languages** (`ar de en fr it ko lt pl`) |
| Open-set | Prototypes (24×64, 8×64) + thresholds (model 0.116, language 0.160) |
| Optimiser | Adam, lr 8e-4 |

Checkpoint (epoch 14) dev metrics: model known-ID 0.788, unknown rejection 0.829, open-set score 0.809;
model balanced open-set acc 0.817, language balanced open-set acc 0.583.

Known TTS systems: Mars5, MeloTTS, Metavoice-1B, MMS-TTS-deu, Griffin-Lim, Bark, Bark-small, several Coqui TTS
models (de/en/fr/it/lt; VITS, Tacotron2, GlowTTS, FastPitch, SpeedySpeech), XTTS v1.1/v2, vixTTS.

## Structure
```
LI_WIN/
├── config/config.yaml      # all hyper-parameters
├── models/                 # frontend.py, transformer.py, li_win.py
├── datasets/               # manifest-based audio dataset
├── utils/                  # checkpoint I/O, config, open-set metrics, seeding
├── scripts/                # inspect_checkpoint.py
├── Test/                   # pytest: forward pass, checkpoint compatibility, utils
├── checkpoints/            # LI_WIN.pth
├── train.py
├── test.py
└── requirements.txt
```

## Setup
```bash
pip install -r requirements.txt
```

## Data format
CSV manifests (`data/train.csv`, `val.csv`, `test.csv`) with columns `path,model,language`.
Rows whose `model` is not a known class are treated as **unknown** during evaluation.

## Usage
```bash
python train.py --config config/config.yaml        # train
python test.py  --config config/config.yaml        # open-set evaluation
python scripts/inspect_checkpoint.py               # print checkpoint metadata
pytest Test/ -v                                    # unit tests
```

## Important notes
The checkpoint stores weights and metadata only, not code. Layer names and shapes are exact,
but some details are **assumptions** (marked in `config.yaml` and module docstrings):
sample rate / clip length, sinc stride, padding and pooling in the front-end, and the internal
maths of the gated attention head. Run `pytest Test/test_checkpoint.py` to check key/shape
compatibility, and replace those parts with your original code where needed.

## Pushing to GitHub
```bash
git init && git add . && git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/<user>/LI_WIN.git
git push -u origin main
```
The checkpoint is ~6.6 MB, fine for git; for larger ones use Git LFS or GitHub Releases.

## License
Add a license of your choice.
