"""Граничные случаи диагностики внешних пар."""

import pandas as pd
import pytest

from scripts.audit_combined26 import audit, measure


def test_rank_is_not_accuracy():
    frame = pd.DataFrame(
        {
            "pair_id": ["a", "a", "b", "b"],
            "true_label": [0, 1, 0, 1],
            "score": [0.5, 0.7, 0.1, 0.2],
        }
    )
    metrics = measure(frame, "score")
    assert metrics["pair_rank"] == 1
    assert metrics["accuracy"] == 0.5
    assert metrics["fp"] == metrics["fn"] == 1
    assert metrics["roc_auc"] == 0.75
    with pytest.raises(ValueError, match="Пары"):
        measure(frame.iloc[:-1], "score")


def test_modified_register(tmp_path):
    (tmp_path / "checksums.json").write_text("{}")
    with pytest.raises(ValueError, match="реестр"):
        audit(tmp_path, "private")
