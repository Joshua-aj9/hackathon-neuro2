"""P2 models: classical ERP baseline, optional Riemannian baseline, and a compact TCN.

All models expose  fit(X, y, X_val, y_val)  and  decision(X) -> raw logit-like scores,
so calibration / thresholds / metrics are shared code.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------------------------------- shared transforms

class Standardiser:
    """Per-channel z-score, fitted on TRAINING epochs only; travels with the checkpoint."""

    def fit(self, X):
        self.mean_ = X.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        self.std_ = (X.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)
        return self

    def transform(self, X):
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def state(self):
        return {"mean": self.mean_.ravel().tolist(), "std": self.std_.ravel().tolist()}

    @classmethod
    def from_state(cls, st):
        s = cls()
        s.mean_ = np.asarray(st["mean"], np.float32)[None, :, None]
        s.std_ = np.asarray(st["std"], np.float32)[None, :, None]
        return s


def euclidean_whitener(X, rel_eps: float = 1e-6) -> np.ndarray:
    """Euclidean alignment (He & Wu 2019): R^-1/2 of one subject's mean spatial covariance.

    Computed from that subject's UNLABELLED epochs only (labels never used). For a new
    user this needs a short unlabelled calibration recording. Pseudo-inverse square
    root: common-average referencing makes R rank C-1, so ~zero eigen-directions are
    dropped instead of being blown up.
    """
    X = np.asarray(X, np.float64)
    R = np.einsum("nct,ndt->cd", X, X) / (X.shape[0] * X.shape[2])
    w, V = np.linalg.eigh(R)
    inv_sqrt = np.zeros_like(w)
    keep = w > rel_eps * w.max()
    inv_sqrt[keep] = 1.0 / np.sqrt(w[keep])
    return ((V * inv_sqrt) @ V.T).astype(np.float32)


def apply_whitener(W, X) -> np.ndarray:
    return np.einsum("cd,ndt->nct", np.asarray(W, np.float32), np.asarray(X, np.float32)).astype(np.float32)


def align_per_subject(X, subjects) -> np.ndarray:
    """Whiten each subject with its own unlabelled reference matrix."""
    out = np.empty_like(X, dtype=np.float32)
    for s in np.unique(subjects):
        m = subjects == s
        out[m] = apply_whitener(euclidean_whitener(X[m]), X[m])
    return out


class PlattCalibrator:
    """p = sigmoid(a * score + b), fitted on the validation subject only."""

    def fit(self, scores, y):
        lr = LogisticRegression(C=1e4, max_iter=1000).fit(np.asarray(scores)[:, None], y)
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def predict(self, scores):
        z = np.clip(self.a * np.asarray(scores, np.float64) + self.b, -50, 50)
        return 1.0 / (1.0 + np.exp(-z))

    def state(self):
        return {"a": self.a, "b": self.b}

    @classmethod
    def from_state(cls, st):
        c = cls()
        c.a, c.b = float(st["a"]), float(st["b"])
        return c


# --------------------------------------------------------------------------- classical

class LDABaseline:
    """Flattened band-passed, decimated ERP samples -> shrinkage LDA (classic ErrP decoder)."""
    name = "lda"

    def __init__(self, seed=42, shuffle_labels=False):
        self.seed, self.shuffle_labels = seed, shuffle_labels

    def fit(self, X, y, X_val=None, y_val=None):
        if self.shuffle_labels:                  # sanity baseline: should give AUROC ~0.5
            y = np.random.default_rng(self.seed).permutation(y)
        self.clf = make_pipeline(StandardScaler(),
                                 LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        self.clf.fit(X.reshape(len(X), -1), y)
        return self

    def decision(self, X):
        return self.clf.decision_function(X.reshape(len(X), -1))


class RiemannBaseline:
    """xDAWN-augmented covariances -> tangent space -> logistic regression (needs pyriemann)."""
    name = "riemann"

    def __init__(self, seed=42, nfilter=4):
        from pyriemann.estimation import XdawnCovariances
        from pyriemann.tangentspace import TangentSpace
        self.clf = make_pipeline(XdawnCovariances(nfilter=nfilter, estimator="lwf"),
                                 TangentSpace(metric="riemann"),
                                 LogisticRegression(C=1.0, class_weight="balanced",
                                                    max_iter=2000))

    def fit(self, X, y, X_val=None, y_val=None):
        self.clf.fit(X.astype(np.float64), y)
        return self

    def decision(self, X):
        return self.clf.decision_function(X.astype(np.float64))


def riemann_available() -> bool:
    try:
        import pyriemann  # noqa: F401
        return True
    except ImportError:
        return False


# --------------------------------------------------------------------------- TCN

class _TemporalBlock(nn.Module):
    """Two causal dilated convs + residual. Causal = left padding only."""

    def __init__(self, ch, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.net = nn.ModuleList()
        for _ in range(2):
            self.net.append(nn.Conv1d(ch, ch, kernel, dilation=dilation))
        self.bn = nn.ModuleList([nn.BatchNorm1d(ch), nn.BatchNorm1d(ch)])
        self.act, self.drop = nn.ELU(), nn.Dropout(dropout)

    def forward(self, x):
        h = x
        for conv, bn in zip(self.net, self.bn):
            h = self.drop(self.act(bn(conv(nn.functional.pad(h, (self.pad, 0))))))
        return self.act(x + h)


class ErrPTCN(nn.Module):
    """[B, C, T] -> logit [B].

    1x1 spatial filtering (C -> n_spatial virtual channels), a stack of causal dilated
    temporal blocks, then learned attention pooling over time (event-aligned pooling:
    the model can weight the ~200-500 ms ErrP window). Deliberately distinct from EEGNet.
    """

    def __init__(self, n_chans, n_times, n_spatial=16, n_hidden=32, kernel=5,
                 dilations=(1, 2, 4), dropout=0.3):
        super().__init__()
        self.kwargs = dict(n_chans=n_chans, n_times=n_times, n_spatial=n_spatial,
                           n_hidden=n_hidden, kernel=kernel, dilations=list(dilations),
                           dropout=dropout)
        self.spatial = nn.Sequential(nn.Conv1d(n_chans, n_spatial, 1, bias=False),
                                     nn.BatchNorm1d(n_spatial), nn.Dropout(dropout))
        self.inp = nn.Conv1d(n_spatial, n_hidden, 1)
        self.blocks = nn.Sequential(*[_TemporalBlock(n_hidden, kernel, d, dropout)
                                      for d in dilations])
        self.attn = nn.Conv1d(n_hidden, 1, 1)
        self.head = nn.Linear(n_hidden, 1)

    def forward(self, x):
        h = self.blocks(self.inp(self.spatial(x)))          # [B, H, T]
        w = torch.softmax(self.attn(h), dim=-1)              # [B, 1, T]
        return self.head((h * w).sum(-1)).squeeze(-1)


TCN_VERSION = "v2"


class TCNModel:
    """v2 (default): early stopping on validation AUROC, lr 3e-4.
    v1 (monitor="loss", lr=1e-3): stopped on validation BCE. In the v1 cross-subject
    run, val BCE was lowest at epoch 0-2 in most folds, so early stopping returned a
    nearly untrained net. BCE also penalises the shift in logit scale/offset between
    subjects, which Platt calibration fixes afterwards anyway; ranking (AUROC) is what
    the model must get right. Diagnosis used validation data only."""
    name = "tcn"

    def __init__(self, seed=42, device="cpu", max_epochs=150, patience=25, batch_size=64,
                 lr=3e-4, weight_decay=1e-2, noise_std=0.1, monitor="auroc", verbose=False,
                 **arch):
        if monitor not in ("auroc", "loss"):
            raise ValueError("monitor must be 'auroc' or 'loss'")
        self.seed, self.device = seed, device
        self.max_epochs, self.patience, self.batch_size = max_epochs, patience, batch_size
        self.lr, self.wd, self.noise_std, self.verbose, self.arch = lr, weight_decay, \
            noise_std, verbose, arch
        self.monitor = monitor
        self.version = TCN_VERSION if (monitor, lr) == ("auroc", 3e-4) else "custom"

    def fit(self, X, y, X_val, y_val):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = ErrPTCN(X.shape[1], X.shape[2], **self.arch).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        pos_weight = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32,
                                  device=self.device)          # class-weighted BCE
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        Xt = torch.from_numpy(X).to(self.device)
        yt = torch.from_numpy(y.astype(np.float32)).to(self.device)
        Xv = torch.from_numpy(X_val).to(self.device)
        yv = torch.from_numpy(y_val.astype(np.float32)).to(self.device)

        best, best_state, bad, self.history = np.inf, None, 0, []
        for ep in range(self.max_epochs):
            self.net.train()
            perm = torch.from_numpy(rng.permutation(len(Xt))).to(self.device)
            tot = 0.0
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                if len(b) < 2:
                    continue
                xb = Xt[b]
                if self.noise_std:
                    xb = xb + self.noise_std * torch.randn_like(xb)
                loss = loss_fn(self.net(xb), yt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            self.net.eval()
            with torch.no_grad():
                v_logit = self.net(Xv)
                vl = loss_fn(v_logit, yv).item()
            v_auc = float(roc_auc_score(y_val, v_logit.cpu().numpy()))
            self.history.append({"epoch": ep, "train_loss": round(tot / len(Xt), 5),
                                 "val_loss": round(vl, 5), "val_auroc": round(v_auc, 5)})
            if self.verbose and ep % 10 == 0:
                print(f"    ep {ep:3d} train {tot / len(Xt):.4f} val {vl:.4f} "
                      f"val_auc {v_auc:.4f}", flush=True)
            crit = -v_auc if self.monitor == "auroc" else vl      # lower is better
            if crit < best - 1e-4:
                best, best_state, bad = crit, copy.deepcopy(self.net.state_dict()), 0
                self.best_epoch = ep
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    @torch.no_grad()
    def decision(self, X):
        self.net.eval()
        out = [self.net(torch.from_numpy(X[i:i + 512]).to(self.device)).cpu().numpy()
               for i in range(0, len(X), 512)]
        return np.concatenate(out)


class TCNEnsemble:
    """Average of raw TCN logits over several seeds (calibrated afterwards like any model).
    No seed is picked by its score, so this is not selection on test data."""
    name = "tcn_ens"

    def __init__(self, seeds=(42, 43, 44), device="cpu", **kw):
        self.seeds, self.device, self.kw = [int(s) for s in seeds], device, kw

    @classmethod
    def from_members(cls, members):
        ens = cls(seeds=[m.seed for m in members])
        ens.members = list(members)
        return ens

    def fit(self, X, y, X_val, y_val):
        self.members = [TCNModel(seed=s, device=self.device, **self.kw).fit(X, y, X_val, y_val)
                        for s in self.seeds]
        return self

    def decision(self, X):
        return np.mean([m.decision(X) for m in self.members], axis=0)


def build(name, seed=42, device="cpu", **kw):
    if name == "lda":
        return LDABaseline(seed=seed)
    if name == "lda_shuffled":
        m = LDABaseline(seed=seed, shuffle_labels=True)
        m.name = "lda_shuffled"
        return m
    if name == "riemann":
        return RiemannBaseline(seed=seed)
    if name == "tcn":
        kw.pop("seeds", None)
        return TCNModel(seed=seed, device=device, **kw)
    if name == "tcn_ens":
        return TCNEnsemble(device=device, **kw)
    raise ValueError(name)


def time_it(fn, n=50):
    fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": round(float(np.mean(ts)), 3), "p95_ms": round(float(np.percentile(ts, 95)), 3)}
