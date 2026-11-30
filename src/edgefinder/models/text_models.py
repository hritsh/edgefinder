"""Models that add the question text (sentence embeddings) to the tabular features.

Both start from the market's log-odds and learn only a correction, like ResidualGBM:

- TextGBM: ResidualGBM plus the top principal components of the question embedding. The PCA is
  fit on training questions only.
- ResidualMLP: a small PyTorch MLP on standardized tabular features, one-hot market type and
  (optionally) the full 384-d embedding. Its output is added to logit(price), and the last layer
  starts at zero, so an untrained network predicts exactly the market price.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from edgefinder.features.price_path import logit
from edgefinder.features.question_type import MARKET_TYPES, market_type
from edgefinder.features.text_embed import embed_questions
from edgefinder.models.gbm import ResidualGBM


class TextGBM(ResidualGBM):
    def __init__(self, features: list[str], n_components: int = 16, **kwargs: Any) -> None:
        kwargs.setdefault("name", "gbm_residual+text")
        super().__init__(features, **kwargs)
        self.n_components = n_components
        self.pca: PCA | None = None

    def _matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        X = super()._matrix(df)
        assert self.pca is not None
        pcs = self.pca.transform(embed_questions(df["question"]))
        for i in range(self.n_components):
            X[f"text_{i}"] = pcs[:, i]
        return X

    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None) -> TextGBM:
        questions = train["question"].drop_duplicates()
        self.pca = PCA(self.n_components, random_state=441).fit(embed_questions(questions))
        super().fit(train, val)
        return self


def _torch():
    import torch

    # LightGBM and torch ship separate OpenMP runtimes; on macOS a multithreaded torch op after
    # LightGBM has trained deadlocks. The MLP is small, so one thread is fast enough.
    torch.set_num_threads(1)
    return torch


class ResidualMLP:
    early_stopping = True

    def __init__(
        self,
        features: list[str],
        use_text: bool = True,
        hidden: tuple[int, int] = (128, 64),
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 1024,
        max_epochs: int = 30,
        patience: int = 3,
        seed: int = 441,
        name: str | None = None,
    ) -> None:
        self.features = [f for f in features if f != "market_type"]
        self.use_type = "market_type" in features
        self.use_text = use_text
        self.hidden, self.dropout = hidden, dropout
        self.lr, self.weight_decay = lr, weight_decay
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.seed = seed
        self.name = name or ("mlp_residual+text" if use_text else "mlp_residual")
        self.net: Any = None
        self.epochs_trained = 0

    def _design(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.features].to_numpy(dtype=np.float32)
        X = np.where(np.isnan(X), self.fill, X)
        parts = [(X - self.mean) / self.std]
        if self.use_type:
            types = pd.Categorical(df["question"].map(market_type), categories=MARKET_TYPES)
            parts.append(np.eye(len(MARKET_TYPES), dtype=np.float32)[types.codes])
        if self.use_text:
            parts.append(embed_questions(df["question"]))
        return np.hstack(parts).astype(np.float32)

    @staticmethod
    def _offset(df: pd.DataFrame) -> np.ndarray:
        return logit(df["price"].to_numpy(dtype=float)).astype(np.float32)

    def _build(self, n_in: int) -> Any:
        import torch.nn as nn

        h1, h2 = self.hidden
        net = nn.Sequential(
            nn.Linear(n_in, h1), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(h2, 1),
        )
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
        return net

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> ResidualMLP:
        torch = _torch()

        torch.manual_seed(self.seed)
        raw = train[self.features].to_numpy(dtype=np.float32)
        self.fill = np.nanmedian(raw, axis=0)
        raw = np.where(np.isnan(raw), self.fill, raw)
        self.mean, self.std = raw.mean(axis=0), raw.std(axis=0) + 1e-6

        def tensors(df: pd.DataFrame):
            return (
                torch.from_numpy(self._design(df)),
                torch.from_numpy(self._offset(df)),
                torch.from_numpy(df["label"].to_numpy(dtype=np.float32)),
            )

        Xt, Ot, yt = tensors(train)
        Xv, Ov, yv = tensors(val)
        self.net = self._build(Xt.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state, bad = np.inf, None, 0
        for epoch in range(self.max_epochs):
            self.net.train()
            for idx in torch.randperm(len(yt), generator=gen).split(self.batch_size):
                opt.zero_grad()
                logits = self.net(Xt[idx]).squeeze(1) + Ot[idx]
                loss_fn(logits, yt[idx]).backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = loss_fn(self.net(Xv).squeeze(1) + Ov, yv).item()
            if v < best - 1e-5:
                best, bad, self.epochs_trained = v, 0, epoch + 1
                best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        assert best_state is not None
        self.net.load_state_dict(best_state)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        torch = _torch()

        self.net.eval()
        with torch.no_grad():
            raw = self.net(torch.from_numpy(self._design(df))).squeeze(1).numpy()
        return 1 / (1 + np.exp(-(raw + self._offset(df))))
