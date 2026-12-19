"""Character-level GPT that reads composed units and predicts whole units.

The four inputs compared in docs/RESULTS.md. Everything after the input is the same:

    tied      one free vector per unit, shared by input and output
    untied    one free vector per unit, separate input and output tables
    switches  input = E_base + E_script + E_case + sum E_mark          separate output table
    sound     input = sum of the nine sound fields of mbyte.sound       separate output table

All inputs go through a LayerNorm before the position embedding is added.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import sound
from .units import switches

INPUTS = ("tied", "untied", "switches", "sound")
SIZES = {  # name: (d, layers, heads)
    "d384-L6": (384, 6, 6), "d256-L6": (256, 6, 4), "d128-L6": (128, 6, 2),
    "d384-L3": (384, 3, 6), "d128-L4": (128, 4, 4),
}


class Block(nn.Module):
    """Pre-LN transformer block. Q and K are RMS-normalised per head (no learned gain)."""

    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q = q * torch.rsqrt(q.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(q.dtype)
        k = k * torch.rsqrt(k.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(k.dtype)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class UnitInput(nn.Module):
    """Unit ids -> sum of field embeddings. `table` is [units, columns]; -1 means "field not used"."""

    def __init__(self, table, sizes, d):
        """sizes: one (first_column, last_column, vocabulary) per embedding; marks use several columns, one table."""
        super().__init__()
        self.spans = [(a, b) for a, b, _ in sizes]
        t = table.clone()
        for a, b, n in sizes:
            t[:, a:b][t[:, a:b] < 0] = n          # padding row
        self.register_buffer("table", t, persistent=False)
        self.emb = nn.ModuleList(nn.Embedding(n + 1, d, padding_idx=n) for _, _, n in sizes)

    def forward(self, ids):
        f = self.table[ids]
        return sum(E(f[..., a:b]).sum(-2) for (a, b), E in zip(self.spans, self.emb))


def switch_table(catalog):
    fs = [switches(tuple(k)) for k in catalog]
    assert len(set(fs)) == len(fs), "unit <-> switches is not 1-1"
    bases = {b: i for i, b in enumerate(sorted({f[0] for f in fs}))}
    marks = {m: i for i, m in enumerate(sorted({m for f in fs for m in f[3]}))}
    w = max(1, max(len(f[3]) for f in fs))
    t = torch.full((len(fs), 3 + w), -1, dtype=torch.long)
    for i, (b, s, up, ms) in enumerate(fs):
        t[i, 0], t[i, 1], t[i, 2] = bases[b], s, int(up)
        for j, m in enumerate(sorted(ms)):
            t[i, 3 + j] = marks[m]
    return t, [(0, 1, len(bases)), (1, 2, 3), (2, 3, 2), (3, 3 + w, max(1, len(marks)))]


def sound_table(catalog):
    ids, sizes, _, _ = sound.build(catalog)
    return torch.tensor(ids, dtype=torch.long), [(i, i + 1, n) for i, n in enumerate(sizes)]


class CharGPT(nn.Module):
    def __init__(self, catalog, inp="switches", size="d384-L6", ctx=1024, zloss=1e-4):
        """catalog: list of unit keys (mbyte.units.unit_keys), most frequent first. A unit's id is its position."""
        super().__init__()
        assert inp in INPUTS, inp
        d, L, h = SIZES[size]
        V = len(catalog)
        self.inp, self.zloss = inp, zloss
        if inp in ("switches", "sound"):
            self.inp_emb = UnitInput(*(switch_table if inp == "switches" else sound_table)(catalog), d)
        else:
            self.inp_emb = nn.Embedding(V, d)
        self.out = None if inp == "tied" else nn.Embedding(V, d)
        self.in_ln = nn.LayerNorm(d, eps=1e-4)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(L))
        self.ln_f = nn.LayerNorm(d)
        self.apply(self._init)
        for b in self.blocks:
            for w in (b.proj.weight, b.fc2.weight):
                nn.init.normal_(w, std=0.02 / math.sqrt(2 * L))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()

    def logits(self, ids):
        with torch.autocast(ids.device.type, enabled=False):      # the sum is normalised in fp32
            h = self.in_ln(self.inp_emb(ids).float())
        h = h + self.pos.weight[: ids.shape[1]]
        for b in self.blocks:
            h = b(h)
        W = self.inp_emb.weight if self.out is None else self.out.weight
        return (self.ln_f(h) @ W.T).float()

    def forward(self, ids):
        """ids [B, T+1] -> (nats per position [B, T], z-loss penalty used only for training)."""
        lg, tgt = self.logits(ids[:, :-1]), ids[:, 1:]
        nll = F.cross_entropy(lg.flatten(0, 1), tgt.flatten(), reduction="none").view_as(tgt)
        z = self.zloss * torch.logsumexp(lg, -1).pow(2).mean() if self.training else lg.new_zeros(())
        return nll, z
