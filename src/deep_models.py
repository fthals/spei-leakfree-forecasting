"""Deep multivariate forecasters (iTransformer, TimeXer, PatchTST, LSTM-MV).

iTransformer and TimeXer are the official THUML implementations (third_party/, MIT licence:
github.com/thuml/iTransformer @ c2426e6 and github.com/thuml/Time-Series-Library @ 4e938a1).
PatchTST is a compact re-implementation of Nie et al. (ICLR 2023): channel-independent patching,
Transformer encoder over patches, flatten head. LSTM-MV is a multivariate LSTM with a 6-step head.

All models: input (B, L, 8 variates), output the persistence-anchored change of the target
variate for leads 1..6. Instance normalisation (use_norm) is off: inputs are already
standardised and anchoring is done through the persistence-anchored target.
"""
import os, sys
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party"))
from models.iTransformer import Model as ITransformer  # noqa: E402

H = 6


def _cfg(L, d_model, e_layers, n_heads=4, dropout=0.1):
    return SimpleNamespace(seq_len=L, pred_len=H, output_attention=False, use_norm=False, d_model=d_model,
                           embed="timeF", freq="m", dropout=dropout, class_strategy="projection",
                           factor=1, n_heads=n_heads, e_layers=e_layers, d_ff=2 * d_model,
                           activation="gelu")


from models.TimeXer import Model as TimeXerNet  # noqa: E402  (official, Time-Series-Library)


class TimeXerWrapper(nn.Module):
    """TimeXer (Wang et al., NeurIPS 2024) in 'MS' mode: the target SPEI-k is the endogenous series
    (moved to the last column, patched); the other 7 variates are exogenous variate tokens."""
    def __init__(self, L, n_vars, tgt, d_model, e_layers, n_heads=4, dropout=0.1):
        super().__init__()
        order = [i for i in range(n_vars) if i != tgt] + [tgt]
        self.register_buffer("order", torch.tensor(order))
        cfg = SimpleNamespace(task_name="long_term_forecast", features="MS", seq_len=L, pred_len=H,
                              use_norm=False, patch_len=4 if L <= 12 else 6, enc_in=n_vars, d_model=d_model,
                              embed="timeF", freq="m", dropout=dropout, factor=1, n_heads=n_heads,
                              e_layers=e_layers, d_ff=2 * d_model, activation="gelu")
        self.net = TimeXerNet(cfg)

    def forward(self, x):
        return self.net(x[:, :, self.order], None, None, None)[:, :, 0]


class InvertedWrapper(nn.Module):
    def __init__(self, net, tgt):
        super().__init__()
        self.net, self.tgt = net, tgt

    def forward(self, x):
        return self.net(x, None, None, None)[:, :, self.tgt]


class PatchTST(nn.Module):
    def __init__(self, L, n_vars, tgt, d_model, e_layers, n_heads=4, dropout=0.1):
        super().__init__()
        self.tgt = tgt
        self.plen, self.stride = (4, 2) if L <= 12 else (6, 3)
        self.n_patch = (L - self.plen) // self.stride + 1
        self.embed = nn.Linear(self.plen, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_patch, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout, activation="gelu",
                                           batch_first=True, norm_first=False)
        self.enc = nn.TransformerEncoder(layer, e_layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.n_patch * d_model, H)

    def forward(self, x):
        # channel independence: the target channel's own history only (as in PatchTST 'MS' usage)
        s = x[:, :, self.tgt]                                     # (B, L)
        p = s.unfold(1, self.plen, self.stride)                   # (B, n_patch, plen)
        h = self.enc(self.drop(self.embed(p) + self.pos))
        return self.head(h.flatten(1))


class LSTMMV(nn.Module):
    def __init__(self, n_vars, d_model, e_layers, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_vars, d_model, num_layers=e_layers, batch_first=True,
                            dropout=dropout if e_layers > 1 else 0.0)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(d_model, H)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(self.drop(h[:, -1]))


def build(name, L, n_vars, tgt, d_model, e_layers):
    if name == "iTransformer":
        return InvertedWrapper(ITransformer(_cfg(L, d_model, e_layers)), tgt)
    if name == "TimeXer":
        return TimeXerWrapper(L, n_vars, tgt, d_model, e_layers)
    if name == "PatchTST":
        return PatchTST(L, n_vars, tgt, d_model, e_layers)
    if name == "LSTM-MV":
        return LSTMMV(n_vars, d_model, e_layers)
    raise ValueError(name)


def fit_predict(name, task, seed, d_model, e_layers, lr=1e-3, bs=32, max_epochs=200, patience=20):
    """Train on task['train'] (masked MSE over the 6 leads), early-stop on task['val'];
    return persistence-anchored change predictions for every sample and the best val MSE."""
    torch.manual_seed(seed); np.random.seed(seed)
    X = torch.tensor(task["X"]); Y = torch.tensor(np.nan_to_num(task["Y"]), dtype=torch.float32)
    M = torch.tensor(~np.isnan(task["Y"]), dtype=torch.float32)
    tr, va = np.where(task["train"])[0], np.where(task["val"])[0]
    net = build(name, task["L"], X.shape[2], task["tgt"], d_model, e_layers)
    opt = torch.optim.Adam(net.parameters(), lr)
    best, state, wait = np.inf, None, 0
    for ep in range(max_epochs):
        net.train()
        perm = tr[np.random.permutation(len(tr))]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = (((net(X[b]) - Y[b]) ** 2) * M[b]).sum() / M[b].sum()
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = ((((net(X[va]) - Y[va]) ** 2) * M[va]).sum() / M[va].sum()).item()
        if v < best - 1e-6:
            best, wait = v, 0
            state = {k: x.clone() for k, x in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return net(X).numpy().astype(float), best, net
