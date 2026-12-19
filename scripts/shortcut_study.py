"""Контроли №26. Пара остаётся у одного исходного чтеца."""

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.tree import DecisionTreeClassifier


def run(ref, pred):
    d = pred.merge(
        ref, on=["sha256", "true_label", "file_id", "pair_id"], validate="one_to_one"
    )
    assert len(d) == 1842 and d.groupby("pair_id").speaker_id.nunique().max() == 1
    y = d.true_label
    for cols in [
        ["sample_rate"],
        ["duration_seconds"],
        ["silence"],
        ["duration_seconds", "silence"],
    ]:
        s = cross_val_predict(
            DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, random_state=42),
            d[cols],
            y,
            groups=d.speaker_id,
            cv=LeaveOneGroupOut(),
            method="predict_proba",
        )[:, 1]
        print(cols, accuracy_score(y, s >= 0.5), roc_auc_score(y, s))
    hit = (d["C Baseline"] >= 0.5) == y
    for group in ["pair_id", "speaker_id"]:
        g = hit.groupby(d[group]).agg(["sum", "size"]).values
        rng = np.random.default_rng(42)
        a = np.array([g[rng.integers(len(g), size=len(g))].sum(0) for i in range(5000)])
        print(group, np.quantile(a[:, 0] / a[:, 1], [0.025, 0.975]))


if __name__ == "__main__":
    run(*(pd.read_csv(p) for p in sys.argv[1:]))
