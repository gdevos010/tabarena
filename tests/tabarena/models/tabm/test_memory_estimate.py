from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabarena.models.tabm.model import TabMModel

#: A config at the top of the search space, where the architecture's parameter count is
#: large enough to move the estimate rather than being swamped by the fixed safety margin.
_LARGE = {"d_block": 1024, "n_blocks": 5, "tabm_k": 32, "num_emb_n_bins": 48, "d_embedding": 16}


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            **{f"n{i}": rng.normal(size=2000).astype(np.float32) for i in range(50)},
            "c": pd.Categorical(rng.choice(list("abcde"), size=2000)),
        }
    )


def _estimate(frame: pd.DataFrame, **hyperparameters) -> float:
    return TabMModel._estimate_memory_usage_static(
        X=frame, hyperparameters={**_LARGE, **hyperparameters}, num_classes=2
    )


def test_packed_arch_is_budgeted_above_the_shared_ones(frame) -> None:
    """``tabm-packed`` holds k copies of every hidden matrix instead of sharing them.

    Budgeting it like the shared architectures under-counts by a factor of k, which on a
    VRAM-budgeted run means too many parallel folds and an OOM.
    """
    mini = _estimate(frame, arch_type="tabm-mini")
    packed = _estimate(frame, arch_type="tabm-packed")
    assert packed > mini * 1.5


def test_batch_ensemble_arch_is_budgeted_above_mini(frame) -> None:
    """``tabm`` shares its matrices but adds per-member r/s/bias vectors on every block."""
    assert _estimate(frame, arch_type="tabm") > _estimate(frame, arch_type="tabm-mini")


def test_unembedded_features_are_budgeted_below_embedded_ones(frame) -> None:
    """Without embeddings each numerical feature enters the backbone as a single scalar."""
    assert _estimate(frame, num_emb_type="none") < _estimate(frame, num_emb_type="pwl")


@pytest.mark.parametrize("num_emb_type", ["pwl", "pwl-tree", "periodic", "periodic-lite", "linear-relu", "none"])
def test_every_embedding_type_produces_a_finite_positive_estimate(frame, num_emb_type: str) -> None:
    estimate = _estimate(frame, num_emb_type=num_emb_type)
    assert np.isfinite(estimate)
    assert estimate > 0


def test_embedding_parameter_counts_rank_as_expected() -> None:
    """The families size differently, and the estimator has to reflect that ordering."""
    kwargs = {"n_numerical": 100, "num_emb_n_bins": 48, "d_embedding": 16, "n_frequencies": 48}
    counts = {
        name: TabMModel._estimate_num_emb_params(num_emb_type=name, **kwargs)
        for name in ("none", "linear-relu", "periodic-lite", "pwl", "periodic")
    }
    assert counts["none"] == 0
    assert list(counts.values()) == sorted(counts.values()), counts


def test_tree_bins_are_budgeted_like_quantile_bins() -> None:
    """Tree bins cap out at ``n_bins``, so the quantile count is a safe upper bound."""
    kwargs = {"n_numerical": 100, "num_emb_n_bins": 48, "d_embedding": 16, "n_frequencies": 48}
    assert TabMModel._estimate_num_emb_params(num_emb_type="pwl-tree", **kwargs) == (
        TabMModel._estimate_num_emb_params(num_emb_type="pwl", **kwargs)
    )
