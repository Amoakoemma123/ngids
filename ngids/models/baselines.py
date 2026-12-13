"""L1 traditional baselines (PIPELINE.md, S4). Hyperparameter grids are small and tuned on validation data with the
same budget for every model family; the chosen setting is stored with the run."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

GRIDS = {
    "lr": [{"C": c} for c in (0.1, 1.0, 10.0)],
    "rf": [{"n_estimators": 200, "max_depth": d, "min_samples_leaf": m} for d in (None, 20) for m in (1, 5)],
    "xgb": [{"n_estimators": 400, "max_depth": d, "learning_rate": lr} for d in (6, 10) for lr in (0.05, 0.2)],
}


def make(name: str, params: dict, seed: int = 0, n_jobs: int = -1):
    if name == "lr":
        return LogisticRegression(max_iter=2000, n_jobs=1, random_state=seed, **params)   # one process: workers copy memory
    if name == "rf":
        return RandomForestClassifier(n_jobs=n_jobs, random_state=seed, **params)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(tree_method="hist", n_jobs=n_jobs, random_state=seed, eval_metric="mlogloss", **params)
    raise KeyError(name)
