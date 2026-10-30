"""Compact transformer classifier (SeqPool head) used for both branches.

Names/shapes match the checkpoint, e.g.
  encoders.encoder0.attn.heads.0.{log_scale,gate,linear_p,linear_g}
  encoders.encoder0.attn.out_proj, norm1.{gamma,beta}, ffn.net.{0,3}, seq_pool.linear, fc
The *internal maths* of GatedHead is a best-effort reconstruction (the checkpoint only
stores parameters, not code). Replace it with your original if Test/test_checkpoint.py
or accuracy shows a mismatch.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedHead(nn.Module):
    """One head over a d_model/num_heads slice. p-branch and g-branch similarity maps
    are blended by a learnable sigmoid gate."""
    def __init__(self, dim_in=8, dim_p=4):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(1))
        self.gate = nn.Parameter(torch.zeros(1))
        self.linear_p = nn.Linear(dim_in, dim_p)
        self.linear_g = nn.Linear(dim_in, dim_p)
        self.dim_p = dim_p

    def forward(self, x):                        # (B, N, dim_in)
        p, g = self.linear_p(x), self.linear_g(x)
        s = self.dim_p ** -0.5
        a_p = F.softmax(p @ p.transpose(1, 2) * s * self.log_scale.exp(), dim=-1)
        a_g = F.softmax(g @ g.transpose(1, 2) * s, dim=-1)
        lam = torch.sigmoid(self.gate)
        return (lam * a_p + (1 - lam) * a_g) @ x  # (B, N, dim_in)


class MultiHead(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.hd = d_model // num_heads
        self.heads = nn.ModuleList([GatedHead(self.hd, self.hd // 2) for _ in range(num_heads)])
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        parts = x.split(self.hd, dim=-1)
        return self.out_proj(torch.cat([h(p) for h, p in zip(self.heads, parts)], dim=-1))


class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.gamma, self.beta, self.eps = nn.Parameter(torch.ones(d)), nn.Parameter(torch.zeros(d)), eps

    def forward(self, x):
        m, v = x.mean(-1, keepdim=True), x.var(-1, unbiased=False, keepdim=True)
        return self.gamma * (x - m) / torch.sqrt(v + self.eps) + self.beta


class FFN(nn.Module):
    def __init__(self, d, hidden, p):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(hidden, d), nn.Dropout(p))

    def forward(self, x):
        return self.net(x)


class Encoder(nn.Module):
    def __init__(self, d, heads, ffn_dim, p):
        super().__init__()
        self.attn, self.norm1 = MultiHead(d, heads), LayerNorm(d)
        self.ffn, self.norm2 = FFN(d, ffn_dim, p), LayerNorm(d)

    def forward(self, x):
        x = self.norm1(x + self.attn(x))
        return self.norm2(x + self.ffn(x))


class SeqPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, 1)

    def forward(self, x):                        # (B,N,D) -> (B,D)
        w = F.softmax(self.linear(x), dim=1)
        return (w * x).sum(dim=1)


class TransformerClassifier(nn.Module):
    def __init__(self, d_model, heads, layers, ffn_dim, dropout, num_classes):
        super().__init__()
        self.encoders = nn.ModuleDict(
            {f"encoder{i}": Encoder(d_model, heads, ffn_dim, dropout) for i in range(layers)})
        self.seq_pool = SeqPool(d_model)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        for enc in self.encoders.values():
            x = enc(x)
        emb = self.seq_pool(x)
        return self.fc(emb), emb
