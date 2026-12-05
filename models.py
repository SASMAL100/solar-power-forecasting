"""LSTM, Transformer and a simplified Mamba (selective state-space) forecaster in PyTorch."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    def __init__(self, d, H):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, H))

    def forward(self, h):  # h: (B, tokens, d) -> concat(mean, last)
        return self.net(torch.cat([h.mean(1), h[:, -1]], -1))


class LSTMForecaster(nn.Module):
    def __init__(self, n_feat, H=16, d=64, layers=2, dropout=0.1):
        super().__init__()
        self.rnn = nn.LSTM(n_feat, d, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, H))

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1])


class PatchEmbed(nn.Module):
    """Groups `patch` consecutive 15-min steps into one token (as in PatchTST)."""
    def __init__(self, n_feat, d, patch=4):
        super().__init__()
        self.patch, self.proj = patch, nn.Linear(n_feat * patch, d)

    def forward(self, x):
        B, L, Fe = x.shape
        return self.proj(x.reshape(B, L // self.patch, self.patch * Fe))


class TransformerForecaster(nn.Module):
    def __init__(self, n_feat, L=96, H=16, d=64, heads=4, layers=2, patch=4, dropout=0.1):
        super().__init__()
        self.embed = PatchEmbed(n_feat, d, patch)
        self.pos = nn.Parameter(torch.zeros(1, L // patch, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm, self.head = nn.LayerNorm(d), Head(d, H)

    def forward(self, x):
        return self.head(self.norm(self.enc(self.embed(x) + self.pos)))


class MambaBlock(nn.Module):
    """Simplified Mamba block: input-dependent (selective) state-space recurrence with a
    sequential scan written in plain PyTorch. Omits the hardware-aware fused CUDA kernel of the
    original paper, so it is slower but functionally the same selective-SSM idea."""
    def __init__(self, d, d_state=8, expand=2, d_conv=4):
        super().__init__()
        self.di, self.ds = d * expand, d_state
        self.dt_rank = max(d // 16, 1)
        self.in_proj = nn.Linear(d, 2 * self.di)
        self.conv = nn.Conv1d(self.di, self.di, d_conv, groups=self.di, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.di, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.di)
        A = torch.arange(1, d_state + 1).float().repeat(self.di, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.di))
        self.out_proj = nn.Linear(self.di, d)

    def forward(self, x):
        B, L, _ = x.shape
        u, z = self.in_proj(x).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[:, :, :L].transpose(1, 2))
        dt, Bm, Cm = torch.split(self.x_proj(u), [self.dt_rank, self.ds, self.ds], -1)
        dt = F.softplus(self.dt_proj(dt))                       # (B, L, di)
        A = -torch.exp(self.A_log)                              # (di, ds)
        dA = torch.exp(dt.unsqueeze(-1) * A)                    # (B, L, di, ds)
        dBu = dt.unsqueeze(-1) * Bm.unsqueeze(2) * u.unsqueeze(-1)
        h, ys = x.new_zeros(B, self.di, self.ds), []
        for t in range(L):
            h = dA[:, t] * h + dBu[:, t]
            ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
        y = torch.stack(ys, 1) + u * self.D
        return self.out_proj(y * F.silu(z))


class MambaForecaster(nn.Module):
    def __init__(self, n_feat, L=96, H=16, d=32, layers=2, patch=4):
        super().__init__()
        self.embed = PatchEmbed(n_feat, d, patch)
        self.blocks = nn.ModuleList([MambaBlock(d) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(d), Head(d, H)

    def forward(self, x):
        h = self.embed(x)
        for blk, nm in zip(self.blocks, self.norms):
            h = h + blk(nm(h))
        return self.head(self.norm(h))


def build(name, n_feat, L, H):
    return {"LSTM": lambda: LSTMForecaster(n_feat, H),
            "Transformer": lambda: TransformerForecaster(n_feat, L, H),
            "Mamba": lambda: MambaForecaster(n_feat, L, H)}[name]()
