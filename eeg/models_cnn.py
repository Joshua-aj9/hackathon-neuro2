"""P1 time-domain EEGNet model and fold-fitted transforms for BNCI2015-013."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class Standardiser:
    """Per-channel z-score fitted on the training subjects only."""

    def fit(self, X: np.ndarray) -> "Standardiser":
        self.mean_ = np.asarray(X.mean(axis=(0, 2), keepdims=True), dtype=np.float32)
        self.std_ = np.asarray(X.std(axis=(0, 2), keepdims=True) + 1e-6, dtype=np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, dtype=np.float32) - self.mean_) / self.std_).astype(np.float32)

    def state(self) -> dict:
        return {"mean": self.mean_.ravel().tolist(), "std": self.std_.ravel().tolist()}

    @classmethod
    def from_state(cls, state: dict) -> "Standardiser":
        result = cls()
        result.mean_ = np.asarray(state["mean"], dtype=np.float32)[None, :, None]
        result.std_ = np.asarray(state["std"], dtype=np.float32)[None, :, None]
        return result


class PlattCalibrator:
    """Validation-subject logistic calibration for model logits/scores."""

    def fit(self, score: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(C=1e4, max_iter=1000).fit(
            np.asarray(score, dtype=np.float64).reshape(-1, 1), np.asarray(y, dtype=np.int64)
        )
        self.a = float(clf.coef_[0, 0])
        self.b = float(clf.intercept_[0])
        return self

    def predict(self, score: np.ndarray) -> np.ndarray:
        z = np.clip(self.a * np.asarray(score, dtype=np.float64) + self.b, -50, 50)
        return 1.0 / (1.0 + np.exp(-z))

    def state(self) -> dict:
        return {"a": self.a, "b": self.b}


class EEGNet(nn.Module):
    """Compact temporal/depthwise spatial CNN; input [batch, channels, time]."""

    def __init__(self, n_chans: int, n_times: int, F1: int = 8, D: int = 2,
                 F2: int = 16, temporal_kernel: int = 7, dropout: float = 0.35):
        super().__init__()
        self.arch = {"n_chans": n_chans, "n_times": n_times, "F1": F1, "D": D,
                     "F2": F2, "temporal_kernel": temporal_kernel, "dropout": dropout}
        self.temporal = nn.Sequential(
            nn.Conv2d(1, F1, (1, temporal_kernel), padding="same", bias=False),
            nn.BatchNorm2d(F1),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(F1, F1 * D, (n_chans, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 2)), nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, temporal_kernel), padding="same",
                      groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 2)), nn.Dropout(dropout),
        )
        with torch.no_grad():
            sample = torch.zeros(1, 1, n_chans, n_times)
            n_features = int(self.separable(self.spatial(self.temporal(sample))).numel())
        self.classifier = nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.separable(self.spatial(self.temporal(x)))
        return self.classifier(x.flatten(1)).squeeze(1)


class EEGNetTrainer:
    def __init__(self, seed: int = 42, device: str = "cpu", max_epochs: int = 120,
                 patience: int = 16, batch_size: int = 128, learning_rate: float = 1e-3,
                 weight_decay: float = 1e-2, noise_std: float = 0.05, verbose: bool = False):
        self.seed, self.device = int(seed), device
        self.max_epochs, self.patience, self.batch_size = max_epochs, patience, batch_size
        self.learning_rate, self.weight_decay = learning_rate, weight_decay
        self.noise_std, self.verbose = noise_std, verbose

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> "EEGNetTrainer":
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = EEGNet(X.shape[1], X.shape[2]).to(self.device)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.learning_rate,
                                      weight_decay=self.weight_decay)
        counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=2)
        class_weights = len(y) / (2.0 * np.maximum(counts, 1))
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32,
                                                            device=self.device))
        xt = torch.from_numpy(np.ascontiguousarray(X)).to(self.device)
        yt = torch.from_numpy(np.asarray(y, dtype=np.int64)).to(self.device)
        xv = torch.from_numpy(np.ascontiguousarray(X_val)).to(self.device)
        yv = torch.from_numpy(np.asarray(y_val, dtype=np.int64)).to(self.device)

        best_loss, best_state, bad_epochs, self.history = float("inf"), None, 0, []
        for epoch in range(self.max_epochs):
            self.net.train()
            order = torch.as_tensor(rng.permutation(len(xt)), device=self.device)
            total_loss = 0.0
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                if len(idx) < 2:
                    continue
                xb, yb = xt[idx], yt[idx]
                if self.noise_std:
                    xb = xb + self.noise_std * torch.randn_like(xb)
                logits = self.net(xb)
                loss = loss_fn(torch.stack((-logits, logits), dim=1), yb)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(idx)

            self.net.eval()
            val_loss_sum = 0.0
            with torch.no_grad():
                for start in range(0, len(xv), 512):
                    logits = self.net(xv[start:start + 512])
                    val_loss_sum += float(loss_fn(torch.stack((-logits, logits), dim=1),
                                                  yv[start:start + 512])) * min(512, len(xv) - start)
            val_loss = val_loss_sum / len(xv)
            self.history.append({"epoch": epoch + 1, "train_loss": total_loss / len(xt),
                                 "val_loss": val_loss})
            if self.verbose and (epoch == 0 or (epoch + 1) % 10 == 0):
                print(f"    epoch {epoch + 1:03d}: train={total_loss / len(xt):.4f} "
                      f"val={val_loss:.4f}", flush=True)
            if val_loss < best_loss - 1e-4:
                best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break
        if best_state is None:
            raise RuntimeError("training did not produce a model checkpoint")
        self.net.load_state_dict(best_state)
        self.best_epoch = int(np.argmin([h["val_loss"] for h in self.history]) + 1)
        self.net.eval()
        return self

    @torch.no_grad()
    def decision(self, X: np.ndarray) -> np.ndarray:
        self.net.eval()
        result = []
        for start in range(0, len(X), 512):
            xb = torch.from_numpy(np.ascontiguousarray(X[start:start + 512])).to(self.device)
            result.append(self.net(xb).detach().cpu().numpy())
        return np.concatenate(result) if result else np.empty(0, dtype=np.float32)


class ShrinkageLDA:
    """Flattened event-related samples with train-fitted scaling and shrinkage LDA."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ShrinkageLDA":
        self.clf = make_pipeline(StandardScaler(),
                                 LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        self.clf.fit(X.reshape(len(X), -1), y)
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        return self.clf.decision_function(X.reshape(len(X), -1))
