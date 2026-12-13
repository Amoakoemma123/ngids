"""S5 open-set novelty scores (PIPELINE.md). Higher score = more likely unknown. All are computed on outputs of a
frozen model; thresholds come from known-only validation data via `threshold_at_known_recall`."""
import numpy as np
from scipy.special import logsumexp, softmax


def msp(logits):
    """Maximum softmax probability baseline (Hendrycks & Gimpel, 2017)."""
    return 1.0 - softmax(np.asarray(logits, float), axis=1).max(1)


def energy(logits, T=1.0):
    """Energy score (Liu et al., 2020): -T * logsumexp(logits / T); higher energy = more unknown."""
    return -T * logsumexp(np.asarray(logits, float) / T, axis=1)


class Prototypes:
    """Class prototypes in embedding space; novelty = distance to the nearest prototype.
    metric='mahalanobis' uses a shared covariance (Lee et al., 2018); 'cosine' uses normalised means."""

    def __init__(self, metric="mahalanobis", eps=1e-6):
        self.metric, self.eps = metric, eps

    def fit(self, Z, y):
        Z, y = np.asarray(Z, float), np.asarray(y)
        self.classes_ = np.unique(y)
        self.mu_ = np.stack([Z[y == c].mean(0) for c in self.classes_])
        if self.metric == "mahalanobis":
            C = np.cov((Z - self.mu_[np.searchsorted(self.classes_, y)]).T) + self.eps * np.eye(Z.shape[1])
            self.P_ = np.linalg.inv(C)
        else:
            self.mu_ = self.mu_ / np.linalg.norm(self.mu_, axis=1, keepdims=True)
        return self

    def distances(self, Z):
        Z = np.asarray(Z, float)
        if self.metric == "mahalanobis":
            D = Z[:, None, :] - self.mu_[None]
            return np.einsum("nkd,de,nke->nk", D, self.P_, D)
        Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        return 1.0 - Zn @ self.mu_.T

    def score(self, Z):
        return self.distances(Z).min(1)

    def predict(self, Z):
        return self.classes_[self.distances(Z).argmin(1)]


def threshold_at_known_recall(novelty_val_known, recall=0.95):
    """Accept `recall` of known validation flows; flows scoring above the threshold are rejected as unknown."""
    return float(np.quantile(np.asarray(novelty_val_known, float), recall, method="higher"))
