"""The recipe study's arms flip settings the training loop reads directly.

Each test pins the mechanism the arm depends on, so an arm cannot quietly become a no-op
without a test noticing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tabm")

from autogluon.core.metrics import get_metric

from tabarena.models.tabm._internal import _tabm_internal

BASE_CONFIG = {
    "problem_type": "binary",
    "device": "cpu",
    "random_state": 0,
    "n_epochs": 3,
    "patience": 100,
    "tabm_k": 4,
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


def _fit(split, **overrides):
    x_train, x_val, y_train, y_val = split
    torch.manual_seed(0)
    model = _tabm_internal.TabMImplementation(
        early_stopping_metric=get_metric("log_loss", problem_type="binary"),
        **{**BASE_CONFIG, **overrides},
    )
    model.fit(x_train, y_train, x_val, y_val, cat_col_names=["c"])
    return model


def _predict(split, **overrides) -> np.ndarray:
    return _fit(split, **overrides).predict_proba(split[1])


@pytest.mark.parametrize(
    "overrides",
    [
        {"share_training_batches": True},
        {"average_logits": True},
        {"betas": (0.9, 0.95)},
    ],
    ids=["shared-batches", "avg-logits", "beta2-95"],
)
def test_recipe_arms_change_the_predictions(split, overrides: dict) -> None:
    """An arm whose setting never reached the training loop would be an invisible no-op."""
    assert not np.array_equal(_predict(split), _predict(split, **overrides))


def test_betas_accept_a_list(split) -> None:
    """Benchmark job specs round-trip through JSON, which turns the tuple into a list."""
    assert np.array_equal(_predict(split, betas=(0.9, 0.95)), _predict(split, betas=[0.9, 0.95]))


def _clip_calls(split, monkeypatch, **overrides) -> list[float]:
    """The pre-clip gradient norms ``clip_grad_norm_`` was called with during a fit."""
    seen: list[float] = []
    real = torch.nn.utils.clip_grad_norm_

    def spy(parameters, max_norm, *args, **kwargs):
        norm = real(parameters, max_norm, *args, **kwargs)
        seen.append(float(norm))
        return norm

    monkeypatch.setattr(_tabm_internal.torch.nn.utils, "clip_grad_norm_", spy)
    _fit(split, **overrides)
    return seen


def test_disabling_gradient_clipping_skips_the_clip(split, monkeypatch) -> None:
    """The ``no-clipping`` arm ties with the baseline whenever the clip never binds.

    That makes a prediction-level check unable to tell "disabled" from "never triggered",
    so this asserts on the call itself instead.
    """
    assert _clip_calls(split, monkeypatch) != []
    assert _clip_calls(split, monkeypatch, gradient_clipping_norm="none") == []
    assert _clip_calls(split, monkeypatch, gradient_clipping_norm=None) == []


def test_clipping_changes_the_predictions_once_it_binds(split, monkeypatch) -> None:
    """At the default learning rate the norm stays under 1.0, so force it above."""
    norms = _clip_calls(split, monkeypatch, lr=0.5)
    assert max(norms) > 1.0, "the fixture is meant to drive the gradient norm past the clip"
    assert not np.array_equal(_predict(split, lr=0.5), _predict(split, lr=0.5, gradient_clipping_norm="none"))


@pytest.mark.parametrize("tabm_k", [1, 8, 16, 64])
def test_the_capacity_arms_build_the_requested_ensemble(split, tabm_k: int) -> None:
    """``k=1`` is a plain MLP; the study's floor arm depends on tabm supporting it."""
    model = _fit(split, tabm_k=tabm_k)
    assert model.model_.k == tabm_k
    assert model.predict_proba(split[1]).shape == (len(split[1]),)


def test_larger_ensembles_hold_more_parameters(split) -> None:
    counts = [sum(p.numel() for p in _fit(split, tabm_k=k).model_.parameters()) for k in (1, 8, 32)]
    assert counts == sorted(counts)
    assert len(set(counts)) == len(counts)
