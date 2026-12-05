"""Revised architecture; intentionally not compatible with legacy checkpoints."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class PairAttention(nn.Module):
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden must be divisible by heads")
        self.heads = heads
        self.dim = hidden // heads
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.out = nn.Linear(hidden, hidden)
        # Chain identity prior only; this is not a geometric distance matrix.
        self.chain_bias = nn.Parameter(torch.zeros(heads, 2, 2))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid, chains):
        b, n, h = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.dim).permute(2, 0, 3, 1, 4)
        score = (q @ k.transpose(-2, -1)) / math.sqrt(self.dim)
        onehot = F.one_hot(chains.clamp(0, 1), 2).to(x.dtype)
        bias = torch.einsum("bni,hij,bmj->bhnm", onehot, self.chain_bias, onehot)
        score = (score + bias).masked_fill(~valid[:, None, None, :], float("-inf"))
        context = self.dropout(score.softmax(-1)) @ v
        result = self.out(context.transpose(1, 2).reshape(b, n, h))
        return result.masked_fill(~valid[:, :, None], 0)


class Block(nn.Module):
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.attention = PairAttention(hidden, heads, dropout)
        self.ff = nn.Sequential(nn.Linear(hidden, 4*hidden), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(4*hidden, hidden))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid, chains):
        x = x + self.dropout(self.attention(self.norm1(x), valid, chains))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x.masked_fill(~valid[:, :, None], 0)


class GraphomerRevision(nn.Module):
    """Both protein embeddings must be complete; padding is explicitly masked.

    chains=0 is protein partner 1, chains=1 is protein partner 2. Use matched constructs.
    Temperature is in kelvin and must come from the assay or specified scenario.
    """
    def __init__(self, input_dim=1280, hidden=256, layers=4, heads=8, dropout=.1):
        super().__init__()
        self.project = nn.Linear(input_dim, hidden)
        self.chain_embedding = nn.Embedding(2, hidden)
        self.blocks = nn.ModuleList([Block(hidden, heads, dropout) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(2*hidden+1, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 2))

    def forward(self, embeddings, valid, chains, temperature_k):
        if embeddings.ndim != 3 or valid.shape != embeddings.shape[:2] or chains.shape != valid.shape:
            raise ValueError("Invalid embedding, mask, or chain shapes")
        if valid.dtype != torch.bool:
            raise ValueError("valid must be a boolean mask")
        if not torch.isfinite(embeddings).all():
            raise ValueError("Embeddings must be finite")
        if ((chains[valid] < 0) | (chains[valid] > 1)).any():
            raise ValueError("Valid tokens require chain identity 0 or 1")
        if temperature_k.numel() != embeddings.shape[0] or not torch.isfinite(temperature_k).all() or (temperature_k <= 0).any():
            raise ValueError("One finite positive temperature in kelvin is required per sample")
        masks=[valid & (chains==i) for i in (0,1)]
        if any((m.sum(1)==0).any() for m in masks):
            raise ValueError("Every sample must contain both proteins")
        x=self.project(embeddings)+self.chain_embedding(chains.clamp(0,1))
        x=x.masked_fill(~valid[:,:,None],0)
        for block in self.blocks:x=block(x,valid,chains)
        pooled=[(x*m[:,:,None]).sum(1)/m.sum(1,keepdim=True) for m in masks]
        temp=(temperature_k.reshape(-1,1).to(x)-298.15)/25
        return self.head(torch.cat([*pooled,temp],dim=-1))


def rate_loss(predicted_logs, measured_logs, ratio_weight=.5):
    """Supervised rate/ratio consistency; no target-window forcing.

    The ratio target is derived from measured rates, not an independent DG label.
    """
    rate=F.smooth_l1_loss(predicted_logs,measured_logs)
    ratio=F.smooth_l1_loss(predicted_logs[:,1]-predicted_logs[:,0],
                           measured_logs[:,1]-measured_logs[:,0])
    return rate+ratio_weight*ratio


def screen(log_rates, matched_wt_log_rates):
    """Post-prediction selection only; does not change model predictions."""
    kd_nm=torch.pow(10.,log_rates[...,1]-log_rates[...,0]+9)
    faster=log_rates>matched_wt_log_rates
    return {"KD_nM":kd_nm,"faster_on":faster[...,0],"faster_off":faster[...,1],
            "meets_point_estimate_targets":faster.all(-1)&(kd_nm>=20)&(kd_nm<=100)}
