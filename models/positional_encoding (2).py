from .imports import *

class PositionalAggregator1D(nn.Module):
    def __init__(self, max_C: int, max_ft: int, device):
        super().__init__()

        self.flattener = nn.Flatten(start_dim=-2, end_dim=-1)
        self.max_C = max_C

        # Create the initial positional encoding
        encoding = self._make_encoding(max_ft, max_C, device)
        self.register_buffer("encoding", encoding)

    @staticmethod
    def _make_encoding(max_ft: int, max_C: int, device):
        pos = torch.arange(
            1, max_ft - 1, device=device
        ).float().unsqueeze(1)

        dim = torch.arange(
            0, max_C, step=2, device=device
        ).float().unsqueeze(0)

        enc = torch.zeros(max_ft, max_C, device=device)

        enc[1:-1, 0::2] = torch.sin(
            pos / (10000 ** (dim / max_C))
        )

        # Support odd max_C values as well
        odd_count = enc[1:-1, 1::2].shape[1]
        enc[1:-1, 1::2] = torch.cos(
            pos / (10000 ** (dim[:, :odd_count] / max_C))
        )

        return enc

    def forward(self, HFM):
        """
        HFM: [B, C, f, t]
        Output: [B, f*t, C]
        """
        B, C, f, t = HFM.shape
        ft = f * t

        out = self.flattener(HFM).transpose(1, 2)

        # Extend encoding if the input sequence is longer
        if ft > self.encoding.shape[0] or C > self.encoding.shape[1]:
            new_ft = max(ft, self.encoding.shape[0])
            new_C = max(C, self.encoding.shape[1])

            new_encoding = self._make_encoding(
                new_ft, new_C, self.encoding.device
            )

            self.encoding = new_encoding

        encoding = self.encoding[:ft, :C].to(dtype=out.dtype)
        out = out + encoding.unsqueeze(0)

        return out