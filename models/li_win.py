"""LI_WIN: language-independent TTS-system attribution with open-set rejection.

waveform -> sinc/conv front-end -> + positional embedding -+-> model_classifier    (24 TTS systems)
                                                           +-> GRL -> language_classifier (8 languages, adversarial)
"""
import torch
import torch.nn as nn
from .frontend import FrontEnd
from .transformer import TransformerClassifier


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grad_reverse(x, lam=1.0):
    return _GradReverse.apply(x, lam)


class PositionalEmbedding(nn.Module):
    def __init__(self, max_len, d):
        super().__init__()
        self.encoding = nn.Parameter(torch.zeros(max_len, d))

    def forward(self, x):                        # (B,N,D)
        return x + self.encoding[: x.size(1)]


class LIWIN(nn.Module):
    def __init__(self, d_model=64, num_heads=8, num_encoder_layers=2, ffn_dim=660, dropout=0.1,
                 num_model_classes=24, num_language_classes=8, max_len=736, frontend=None,
                 sample_rate=16000):
        super().__init__()
        fe = frontend or {}
        self.front_end = FrontEnd(fe.get("sinc_filters", 70), fe.get("sinc_kernel", 129),
                                  fe.get("sinc_stride", 8), tuple(fe.get("channels", (32, 32, 64, 64))),
                                  fe.get("time_pool", 2), sample_rate)
        self.positional_embedding = PositionalEmbedding(max_len, d_model)
        self.model_classifier = TransformerClassifier(d_model, num_heads, num_encoder_layers,
                                                      ffn_dim, dropout, num_model_classes)
        self.language_classifier = TransformerClassifier(d_model, num_heads, num_encoder_layers,
                                                         ffn_dim, dropout, num_language_classes)

    def forward(self, wav, grl_lambda=0.1):
        """wav: (B, T) -> dict(model_logits, language_logits, embedding)"""
        tokens = self.positional_embedding(self.front_end(wav))
        model_logits, emb = self.model_classifier(tokens)
        lang_logits, _ = self.language_classifier(grad_reverse(tokens, grl_lambda))
        return {"model_logits": model_logits, "language_logits": lang_logits, "embedding": emb}


def build_model(cfg):
    m = cfg["model"]
    return LIWIN(d_model=m["d_model"], num_heads=m["num_heads"],
                 num_encoder_layers=m["num_encoder_layers"], ffn_dim=m["ffn_dim"],
                 dropout=m["dropout"], num_model_classes=m["num_model_classes"],
                 num_language_classes=m["num_language_classes"], max_len=m["max_len"],
                 frontend=m["frontend"], sample_rate=cfg["data"]["sample_rate"])
