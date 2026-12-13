"""Feature preparation fitted on the TRAINING part only (PIPELINE.md, S2 rules).

Numeric flow counts are heavy-tailed; they are log1p-transformed and then standardised with training statistics
(the previous series found a network that silently learned nothing from min-max-scaled heavy-tailed counts).
Categorical fields are one-hot encoded with categories seen in training; unseen values map to an all-zero vector.
"""
import numpy as np
import pandas as pd

from .data.schema import CATEGORICAL, NUMERIC


class FlowFeatures:
    def __init__(self, numeric=NUMERIC, categorical=CATEGORICAL, extra_numeric=(), max_categories=30):
        self.numeric = list(numeric) + list(extra_numeric)
        self.categorical = list(categorical)
        self.max_categories = max_categories

    def fit(self, df: pd.DataFrame):
        X = np.log1p(df[self.numeric].apply(pd.to_numeric, errors="coerce").fillna(0).clip(lower=0).values)
        self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-8
        self.cats_ = {c: df[c].astype(str).value_counts().index[:self.max_categories].tolist() for c in self.categorical}
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """float32 output written into one pre-allocated array (no float64 copy of the whole matrix), in chunks, so
        7M-flow frames fit in memory. Same values as before."""
        n_cat = sum(len(c) for c in self.cats_.values())
        out = np.zeros((len(df), len(self.numeric) + n_cat), dtype=np.float32)
        step = 1_000_000
        for a in range(0, len(df), step):
            sub = df.iloc[a:a + step]
            X = np.log1p(sub[self.numeric].apply(pd.to_numeric, errors="coerce").fillna(0).clip(lower=0).values)
            out[a:a + step, :len(self.numeric)] = (X - self.mean_) / self.std_
            col = len(self.numeric)
            for c, cats in self.cats_.items():
                pos = {v: i for i, v in enumerate(cats)}
                idx = np.fromiter((pos.get(v, -1) for v in sub[c].astype(str).values), dtype=np.int64, count=len(sub))
                r = np.flatnonzero(idx >= 0)
                out[a + r, col + idx[r]] = 1.0
                col += len(cats)
        return out

    def names(self) -> list[str]:
        return self.numeric + [f"{c}={v}" for c, cats in self.cats_.items() for v in cats]
