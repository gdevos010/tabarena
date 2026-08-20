"""Numerical feature embeddings for TabM.

TabM's TabArena recipe embeds numerical features with piecewise-linear embeddings over
quantile bins. ``rtdl_num_embeddings`` offers two more families that ``tabm.TabM``
accepts, and the piecewise-linear family has a second way of choosing its bins, so this
module makes the choice a hyperparameter (see :mod:`tabarena.models.tabm.study`):

* ``pwl`` / ``pwl-tree`` -- piecewise-linear embeddings. The bins come from feature
  quantiles (``pwl``) or from a per-feature decision tree fit against the target
  (``pwl-tree``). Tree bins are target-aware, so they place boundaries where the target
  actually changes rather than where the feature mass is.
* ``periodic`` / ``periodic-lite`` -- PLR embeddings: random Fourier features followed by
  a linear layer and ReLU. The lite variant shares that linear layer across features,
  which is much cheaper on wide data.
* ``linear-relu`` -- the plain linear-plus-ReLU embedding, as an ablation floor: it isolates
  how much of the benefit comes from embedding at all rather than from the specific family.
* ``none`` -- feed the scalar features straight to the backbone.

The embedding is fit on the training split only; ``pwl-tree`` additionally reads the
training targets, which is the same data the model itself is fit on.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import rtdl_num_embeddings

if TYPE_CHECKING:
    import torch
    from torch import nn

#: Every supported value of the ``num_emb_type`` hyperparameter.
NUM_EMB_TYPES = ("none", "pwl", "pwl-tree", "periodic", "periodic-lite", "linear-relu")

#: Embedding types that need bins computed from the training features. Their bin count is
#: bounded by the number of training rows, so a tiny training split rules them out.
BINNED_NUM_EMB_TYPES = ("pwl", "pwl-tree")


def build_num_embeddings(
    num_emb_type: str,
    *,
    x_num_train: torch.Tensor,
    y_train: torch.Tensor | None,
    regression: bool,
    d_embedding: int,
    n_bins: int,
    n_frequencies: int = 48,
    frequency_init_scale: float = 0.01,
    tree_min_samples_leaf: int = 64,
    tree_min_impurity_decrease: float = 1e-4,
) -> nn.Module | None:
    """Build the numerical embedding module named by ``num_emb_type``.

    Args:
        num_emb_type: one of :data:`NUM_EMB_TYPES`.
        x_num_train: the preprocessed numerical training features, used to compute bins.
        y_train: the training targets, required by ``pwl-tree`` and ignored otherwise.
        regression: whether ``y_train`` holds regression targets, which selects the
            decision tree ``pwl-tree`` fits per feature.
        d_embedding: the per-feature embedding width.
        n_bins: the number of bins for the piecewise-linear family. It is also the tree's
            ``max_leaf_nodes``, so it caps the tree-based bin count too.
        n_frequencies: the number of Fourier frequencies for the periodic family.
        frequency_init_scale: the standard deviation the periodic family's frequencies are
            initialized from. The embeddings paper reports this as the family's most
            sensitive hyperparameter, which is why the study samples it.
        tree_min_samples_leaf: minimum samples per leaf for ``pwl-tree``.
        tree_min_impurity_decrease: minimum impurity decrease for a ``pwl-tree`` split.

    Returns:
        The embedding module, or ``None`` for ``num_emb_type="none"``, which is what
        ``tabm.TabM`` expects when the numerical features go in unembedded.
    """
    if num_emb_type not in NUM_EMB_TYPES:
        raise ValueError(f"Unknown num_emb_type {num_emb_type!r}. Supported: {sorted(NUM_EMB_TYPES)}.")
    if num_emb_type == "none":
        return None

    n_features = x_num_train.shape[1]
    if num_emb_type in BINNED_NUM_EMB_TYPES:
        bins = compute_num_emb_bins(
            num_emb_type,
            x_num_train=x_num_train,
            y_train=y_train,
            regression=regression,
            n_bins=n_bins,
            tree_min_samples_leaf=tree_min_samples_leaf,
            tree_min_impurity_decrease=tree_min_impurity_decrease,
        )
        # version="B" is required by tabm.TabM: it is the variant whose first linear layer
        # is shared across features, which the ensemble's scaling relies on.
        return rtdl_num_embeddings.PiecewiseLinearEmbeddings(
            bins, d_embedding=d_embedding, activation=False, version="B"
        )
    if num_emb_type in ("periodic", "periodic-lite"):
        return rtdl_num_embeddings.PeriodicEmbeddings(
            n_features,
            d_embedding=d_embedding,
            n_frequencies=n_frequencies,
            frequency_init_scale=frequency_init_scale,
            activation=True,
            lite=num_emb_type == "periodic-lite",
        )
    return rtdl_num_embeddings.LinearReLUEmbeddings(n_features, d_embedding=d_embedding)


def compute_num_emb_bins(
    num_emb_type: str,
    *,
    x_num_train: torch.Tensor,
    y_train: torch.Tensor | None,
    regression: bool,
    n_bins: int,
    tree_min_samples_leaf: int = 64,
    tree_min_impurity_decrease: float = 1e-4,
) -> list[torch.Tensor]:
    """The bin edges for the piecewise-linear family, per feature.

    ``pwl`` splits on feature quantiles, so its edges depend only on how the feature's
    values are distributed. ``pwl-tree`` fits a decision tree per feature against the
    target and takes its split thresholds, so its edges land where the target changes and
    an uninformative feature ends up with few of them.
    """
    if num_emb_type == "pwl":
        return rtdl_num_embeddings.compute_bins(x_num_train, n_bins=n_bins)
    if y_train is None:
        raise ValueError("num_emb_type='pwl-tree' fits a decision tree per feature, so it needs y_train.")
    # compute_bins fits one sklearn tree per feature on CPU, so keep the tensors there.
    return rtdl_num_embeddings.compute_bins(
        x_num_train.cpu(),
        n_bins=n_bins,
        y=y_train.cpu(),
        regression=regression,
        # max_leaf_nodes is set from n_bins by compute_bins and must not be passed here.
        tree_kwargs={
            "min_samples_leaf": tree_min_samples_leaf,
            "min_impurity_decrease": tree_min_impurity_decrease,
        },
    )
