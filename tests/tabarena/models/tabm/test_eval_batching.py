from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tabm")

from autogluon.core.metrics import get_metric

from tabarena.models.tabm._internal._tabm_internal import TabMImplementation
from tabarena.models.tabm.model import TabMModel

BASE_CONFIG = {
    "problem_type": "binary",
    "device": "cpu",
    "random_state": 0,
    "n_epochs": 2,
    "patience": 100,
    "tabm_k": 2,
    "d_block": 16,
    "num_emb_n_bins": 8,
}


@pytest.fixture
def split():
    rng = np.random.default_rng(0)
    n = 400
    frame = pd.DataFrame(
        {
            "a": rng.normal(size=n).astype(np.float32),
            "b": rng.normal(size=n).astype(np.float32),
            "c": pd.Categorical(rng.choice(list("xyz"), size=n)),
        }
    )
    target = pd.Series((frame["a"] + rng.normal(scale=0.3, size=n) > 0).astype(int))
    return frame.iloc[:300], frame.iloc[300:], target.iloc[:300], target.iloc[300:]


def _fit(split, **overrides) -> TabMImplementation:
    x_train, x_val, y_train, y_val = split
    torch.manual_seed(0)
    model = TabMImplementation(
        early_stopping_metric=get_metric("log_loss", problem_type="binary"),
        **{**BASE_CONFIG, **overrides},
    )
    model.fit(x_train, y_train, x_val, y_val, cat_col_names=["c"])
    return model


@pytest.mark.parametrize("multiplier", [1.0, 2.0, 4.0, 8.0])
def test_multiplier_scales_the_prediction_batch(split, multiplier: float) -> None:
    baseline = _fit(split).eval_batch_size_
    assert _fit(split, eval_batch_size_multiplier=multiplier).eval_batch_size_ == baseline * multiplier


@pytest.mark.parametrize("multiplier", [2.0, 4.0, 8.0])
def test_predictions_do_not_depend_on_the_prediction_batch(split, multiplier: float) -> None:
    """The throughput study's premise: its arms are the same model, timed differently.

    Prediction batches only decide how the rows are chunked through an identical forward
    pass, so an arm that changed the predictions would be measuring something else.
    """
    _, x_val, _, _ = split
    reference = _fit(split).predict_proba(x_val)
    scaled = _fit(split, eval_batch_size_multiplier=multiplier).predict_proba(x_val)
    assert np.array_equal(reference, scaled)


def test_an_explicit_eval_batch_size_still_wins(split) -> None:
    """The multiplier only resolves the "auto" case, so an absolute size is unaffected."""
    assert _fit(split, eval_batch_size=64, eval_batch_size_multiplier=8.0).eval_batch_size_ == 64


@pytest.mark.parametrize("multiplier", [0.0, -1.0])
def test_a_non_positive_multiplier_is_rejected(split, multiplier: float) -> None:
    with pytest.raises(ValueError, match="eval_batch_size_multiplier must be positive"):
        _fit(split, eval_batch_size_multiplier=multiplier)


def test_a_fractional_multiplier_never_rounds_to_zero(split) -> None:
    assert _fit(split, eval_batch_size_multiplier=0.001).eval_batch_size_ == 1


def test_the_memory_estimate_tracks_the_multiplier() -> None:
    """A larger prediction batch has to raise the budget, or a run could OOM on predict."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({f"n{i}": rng.normal(size=50_000).astype(np.float32) for i in range(20)})
    hyperparameters = {"d_block": 512, "n_blocks": 3, "tabm_k": 32}

    def estimate(multiplier: float) -> float:
        return TabMModel._estimate_memory_usage_static(
            X=frame,
            hyperparameters={**hyperparameters, "eval_batch_size_multiplier": multiplier},
            num_classes=2,
        )

    assert estimate(8.0) > estimate(1.0)
