"""Sinc band-pass filterbank + 2D conv front-end.

Parameter names/shapes follow checkpoints/LI_WIN.pth:
  front_end.sinc_layer.band_pass        (70, 129)   <- buffer
  front_end.bn                          BatchNorm2d(1)
  front_end.conv_blocks.{0..3}          32,32,64,64 channels
Padding, strides, pooling and the abs() nonlinearity are ASSUMED.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SincLayer(nn.Module):
    def __init__(self, n_filters=70, kernel=129, stride=8, sample_rate=16000):
        super().__init__()
        self.stride, self.kernel = stride, kernel
        self.register_buffer("band_pass", self._init_filters(n_filters, kernel, sample_rate))

    @staticmethod
    def _init_filters(n, k, sr):
        # Linearly spaced band-pass sinc filters with a Hamming window (placeholder init;
        # real values come from the checkpoint).
        edges = torch.linspace(50.0, sr / 2 - 100.0, n + 1) / sr
        t = torch.arange(k) - (k - 1) / 2
        win = torch.hamming_window(k, periodic=False)
        filt = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            h = 2 * hi * torch.sinc(2 * hi * t) - 2 * lo * torch.sinc(2 * lo * t)
            filt.append(h * win)
        filt = torch.stack(filt)
        return filt / filt.abs().max(dim=1, keepdim=True).values.clamp_min(1e-8)

    def forward(self, wav):                      # wav: (B, T)
        x = wav.unsqueeze(1)
        return F.conv1d(x, self.band_pass.unsqueeze(1), stride=self.stride,
                        padding=self.kernel // 2)  # (B, F, T')


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, use_normalizer, use_downsampler, time_pool):
        super().__init__()
        self.normalizer = nn.Sequential(nn.BatchNorm2d(cin)) if use_normalizer else None
        self.layers = nn.Sequential(
            nn.Conv2d(cin, cout, (2, 5)),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, (2, 3)),
        )
        self.downsampler = nn.Conv2d(cin, cout, (1, 3)) if use_downsampler else None
        self.pool = nn.AvgPool2d((1, time_pool)) if time_pool > 1 else nn.Identity()

    @staticmethod
    def _same_pad(x, kh, kw):
        # asymmetric "same" padding so kernel (kh,kw) keeps the spatial size
        return F.pad(x, (kw // 2, kw - 1 - kw // 2, kh // 2, kh - 1 - kh // 2))

    def forward(self, x):
        res = x
        if self.normalizer is not None:
            x = self.normalizer(x)
        h = self.layers[0](self._same_pad(x, 2, 5))
        h = self.layers[2](self.layers[1](h))
        h = self.layers[3](self._same_pad(h, 2, 3))
        if self.downsampler is not None:
            res = self.downsampler(self._same_pad(res, 1, 3))
        return self.pool(h + res)


class FrontEnd(nn.Module):
    def __init__(self, n_filters=70, kernel=129, stride=8, channels=(32, 32, 64, 64),
                 time_pool=2, sample_rate=16000):
        super().__init__()
        self.sinc_layer = SincLayer(n_filters, kernel, stride, sample_rate)
        self.bn = nn.BatchNorm2d(1)
        cins = [1] + list(channels[:-1])
        self.conv_blocks = nn.ModuleList()
        for i, (ci, co) in enumerate(zip(cins, channels)):
            self.conv_blocks.append(
                ConvBlock(ci, co, use_normalizer=(ci == co and i > 0),
                          use_downsampler=(ci != co), time_pool=time_pool))

    def forward(self, wav):                      # (B, T) -> (B, N, C)
        x = self.sinc_layer(wav).abs().unsqueeze(1)   # (B,1,F,T')
        x = self.bn(x)
        for blk in self.conv_blocks:
            x = blk(x)
        return x.mean(dim=2).transpose(1, 2)    # average over filters -> (B, N, C)
